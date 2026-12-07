"""Generate docs/support_matrix.md from support-harness results (src/interpctl/support.py).

    python scripts/gen_support_matrix.py --run            # run every laptop-buildable family (tiny random models, CPU)
                                                              # -> docs/bench/support/mock_<family>.json, then render
    python scripts/gen_support_matrix.py                  # render only (e.g. after copying GPU cluster real_*.json files in)
    python scripts/gen_support_matrix.py --add COL=HUB_ID [--about "..."]
                                                          # a new tested family from a Hub config (or a local config.json):
                                                          # src/interpctl/tiny_configs/COL.json + mock_COL.json + the matrix

Rows are every op the engine registers (Engine.op_*, what the server exposes and `interpctl help` lists), so an op with
no result in a column is shown as unchecked and a new op cannot hide.

scripts/gen_site_data.py parses the sections "Tiny random models", "Real checkpoints", "What each identity check tests" and
"Refusal and failure messages" of the output; keep their titles and table layouts in sync with it."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from interpctl.support import HEAD_OPS  # noqa: E402  (the ops behind arch flag head_math)

DATA = ROOT / "docs" / "bench" / "support"
OUT = ROOT / "docs" / "support_matrix.md"

# refusals that exist because the numbers would otherwise be silently wrong on that family (correctness guards)
GUARDS = [r"normalises (them|the attention output) first", r"re-implements the Qwen3 attention block",
          r"re-implements the attention block by hand", r"uses sliding_attention", r"sliding-window layer"]
# crashes seen on a real run and fixed after it (the fix turns them into a LabError; not re-run on that hardware): op -> fix
FIXED_AFTER = {}
# real_*.json results recorded before an op's code or interface changed: they describe a different op, so they are dropped
# (the cells show as unchecked) until a GPU run re-checks them. Ops removed since are dropped anyway (rows = Engine.op_*).
STALE_REAL = {}
# the same for single cells: (real_<stem>.json stem, op) -> why
STALE_REAL_CELL = {(m, op): "extended from Qwen3 to Llama / Gemma-2 after the recorded run, which refused it"
                   for m in ("meta-llama_Llama-3.2-1B-Instruct",) for op in HEAD_OPS}
CODE = {"fixed": "grd*", "ok": "ok", "ran": "run", "refused": "ref", "guarded": "grd", "crash": "CRASH", "broken": "BROKEN",
        "check_error": "chk?", "no_case": "?", None: "·"}
LEGEND = {
    "ok": "the op ran and its identity check held",
    "ran": "the op ran but has no identity check, so this only shows that it returns without error",
    "refused": "refused with a `LabError` that names the missing capability and an alternative",
    "guarded": "refused because the op would return wrong numbers on this family (sandwich norms, an attention layout the "
               "head-math ops are not validated for, sliding-window layers)",
    "fixed": "crashed on the real run; fixed since (now a `LabError`) but not re-run on that hardware",
    "crash": "raised an exception other than `LabError`",
    "broken": "ran, but its identity check failed or it left state behind",
    "check_error": "the identity check itself raised",
    "no_case": "the op has no harness case",
    None: "not checked",
}
REAL_ORDER = ["Qwen_Qwen3-1.7B", "google_gemma-2-2b-it", "meta-llama_Llama-3.2-1B-Instruct", "AntonV_mamba2-1.3b-hf",
              "Qwen_Qwen3.5-0.8B", "fla-hub_delta_net-1.3B-100B", "m-a-p_1.3B-100B-GatedDeltaNet-pure", "fla-hub_rwkv7-1.47B-pile"]
REAL_SHORT = {"Qwen_Qwen3-1.7B": "Qwen3-1.7B", "google_gemma-2-2b-it": "Gemma-2-2B-it", "meta-llama_Llama-3.2-1B-Instruct": "Llama-3.2-1B",
              "AntonV_mamba2-1.3b-hf": "Mamba2-1.3B", "Qwen_Qwen3.5-0.8B": "Qwen3.5-0.8B", "fla-hub_delta_net-1.3B-100B": "DeltaNet-1.3B",
              "m-a-p_1.3B-100B-GatedDeltaNet-pure": "GDN-1.3B", "fla-hub_rwkv7-1.47B-pile": "RWKV7-1.47B"}
# tiny-model column -> the real checkpoint of that family (real_<stem>.json) or None. What sets each family apart is
# support.ABOUT (a tiny_configs/<column>.json carries its own "_about").
REAL_OF = {
    "qwen3": "Qwen_Qwen3-1.7B", "gemma2": "google_gemma-2-2b-it", "llama": "meta-llama_Llama-3.2-1B-Instruct",
    "qwen3next_linear": None, "mamba2": "AntonV_mamba2-1.3b-hf", "qwen35_hybrid": "Qwen_Qwen3.5-0.8B",
    "fla_deltanet": "fla-hub_delta_net-1.3B-100B", "fla_gdn": "m-a-p_1.3B-100B-GatedDeltaNet-pure", "fla_rwkv7": "fla-hub_rwkv7-1.47B-pile",
    "fla_transformer": None, "mistral": None, "qwen2": None, "gpt2": None, "phi3": None, "olmo2": None,
}
# op groups that the family summary names instead of listing their members
GROUPS = [("state ops", ("conv_sweep", "head_stats", "kernel_sweep", "state_attn", "state_sweep", "write_strength")),
          ("head-math ops", tuple(sorted(HEAD_OPS)))]


def run_local(fams):
    from interpctl import support

    DATA.mkdir(parents=True, exist_ok=True)
    out = {}
    for fam in fams:
        model, need = support.FAMILIES[fam]
        why = support.unavailable(need)
        if why:
            (DATA / f"mock_{fam}.json").write_text(json.dumps({"family_col": fam, "model": model, "unavailable": why}, indent=1))
            print(f"{fam}: unavailable ({why})")
            continue
        wd = tempfile.mkdtemp(prefix=f"sup_{fam}_")  # the tiny checkpoint and the run's arrays; deleted after the run
        try:
            e = support.engine_for(fam, wd)
            res = support.run_all(e)
            del e
        finally:
            shutil.rmtree(wd, ignore_errors=True)
        out[fam] = write(fam, res)
        print(fam, dict(Counter(r["status"] for r in res["ops"].values())))
    return out


def write(fam, res):
    keep = ("status", "error", "identity", "identity_ok", "in_setup", "leak")
    slim = {**{k: v for k, v in res.items() if k != "ops"}, "family_col": fam,
            "ops": {op: {k: r[k] for k in keep if k in r} for op, r in res["ops"].items()}}
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / f"mock_{fam}.json").write_text(json.dumps(slim, indent=1) + "\n")
    return slim


def status(r):
    if r is None:
        return None
    s = r["status"]
    if s == "refused" and any(re.search(g, r.get("error", "")) for g in GUARDS):
        return "guarded"
    if s == "crash" and r.get("_op") in FIXED_AFTER:
        return "fixed"
    return s


def cell_status(res, op):
    r = (res or {}).get("ops", {}).get(op)
    return status(r and {**r, "_op": op})


def registry():
    from interpctl.engine import Engine

    return sorted(k[3:] for k in dir(Engine) if k.startswith("op_"))


def table(cols, ops, notes):
    """cols: [(header, result dict or None)]."""
    lines = ["| op | " + " | ".join(h for h, _ in cols) + " |", "|---|" + "---|" * len(cols)]
    for op in ops:
        cells = []
        for h, res in cols:
            r = (res or {}).get("ops", {}).get(op)
            r = r and {**r, "_op": op}
            s = status(r)
            c = CODE[s]
            if s in ("refused", "guarded", "crash", "broken", "check_error", "fixed"):
                msg = re.sub(r"\s+", " ", r.get("error") or "; ".join(r.get("leak", [])) or r.get("identity", ""))[:220]
                if s == "fixed":
                    msg = f"{FIXED_AFTER[op]} (was: {msg})"
                key = (op, msg)
                if key not in notes:
                    notes[key] = len(notes) + 1
                c += f"<sup>{notes[key]}</sup>"
            cells.append(c)
        lines.append(f"| `{op}` | " + " | ".join(cells) + " |")
    return lines


def counts(cols, ops):
    keys = ("ok", "ran", "refused", "guarded", "fixed", "crash", "broken", None)
    lines = ["| column | " + " | ".join(CODE[k] for k in keys) + " |", "|---|" + "---|" * len(keys)]
    for h, res in cols:
        c = Counter(cell_status(res, op) for op in ops)
        lines.append(f"| {h} | " + " | ".join(str(c.get(k, 0)) for k in keys) + " |")
    return lines


def legend(cols, ops):
    seen = {cell_status(res, op) for _, res in cols for op in ops}
    show = [k for k in LEGEND if k in seen or k in ("ok", "ran", "refused", "guarded", "crash", "broken", None)]
    return ["| code | meaning |", "|---|---|"] + [f"| `{CODE[k]}` | {LEGEND[k]} |" for k in show]


def refused_text(res, ops):
    st = {op: cell_status(res, op) for op in ops}
    rest = {op for op, s in st.items() if s in ("refused", "guarded")}
    parts = []
    for label, members in GROUPS:
        if set(members) <= rest:
            parts.append(label)
            rest -= set(members)
    parts += [f"`{op}`" + (" (grd)" if st[op] == "guarded" else "") for op in sorted(rest)]
    bad = [f"`{op}` ({CODE[s]})" for op, s in st.items() if s in ("crash", "broken", "check_error", "no_case")]
    return ", ".join(parts + bad) or "none"


def families(mcols, real, ops):
    from interpctl import support

    out = ["| family | what sets it apart | tiny model runs on | ok / run / refused | refused on the tiny model | real checkpoint |",
           "|---|---|---|---|---|---|"]
    for fam, res in mcols:
        arch, stem = support.ABOUT.get(fam, ""), REAL_OF.get(fam)
        where = "A100 (fla needs CUDA)" if support.FAMILIES[fam][1] else "CPU"
        if res is None:
            n, refused = "·", "not checked"
        else:
            c = Counter(cell_status(res, op) for op in ops)
            n, refused = f"{c['ok']} / {c['ran']} / {c['refused'] + c['guarded']}", refused_text(res, ops)
        if stem is None:
            ckpt = "none"
        elif real.get(stem, {}).get("ops"):
            ckpt = REAL_SHORT[stem]
        else:
            ckpt = f"{REAL_SHORT[stem]} (did not load)"
        out.append(f"| `{fam}` | {arch} | {where} | {n} | {refused} | {ckpt} |")
    out += ["", "State ops: " + ", ".join(f"`{o}`" for o in GROUPS[0][1]) + ". They read or patch a recurrent state, so "
            "pure softmax families refuse them. Head-math ops: " + ", ".join(f"`{o}`" for o in GROUPS[1][1])
            + ". They recompute the attention block by hand (see [Family-specific behaviour](#family-specific-behaviour)). "
            "`grd` marks a guarded op."]
    return out


def real_vs_tiny(mcols, real, ops):
    tiny = dict(mcols)
    out = ["| real checkpoint | tiny model | ops whose outcome differs (tiny → real) |", "|---|---|---|"]
    for fam, stem in REAL_OF.items():
        res = real.get(stem, {}) if stem else {}
        if not res.get("ops") or not tiny.get(fam):
            continue
        d = [f"`{op}` {CODE[a]} → {CODE[b]}" for op in ops
             if (a := cell_status(tiny[fam], op)) != (b := cell_status(res, op))]
        out.append(f"| {REAL_SHORT[stem]} | `{fam}` | {', '.join(d) or 'none'} |")
    return out


def render():
    from interpctl import support

    ops = registry()
    mock = {p.stem[5:]: json.loads(p.read_text()) for p in sorted(DATA.glob("mock_*.json"))}
    real = {p.stem[5:]: json.loads(p.read_text()) for p in sorted(DATA.glob("real_*.json"))}
    for t, r in real.items():
        for op in STALE_REAL:
            r.get("ops", {}).pop(op, None)
        for m, op in STALE_REAL_CELL:
            if m == t:
                r.get("ops", {}).pop(op, None)
    mcols = [(f, mock.get(f) if mock.get(f, {}).get("ops") else None) for f in support.FAMILIES]
    for f in list(support.FAMILIES):  # GPU-only mocks come from the GPU job (real_mock-fla-*.json)
        if dict(mcols)[f] is None and real.get(support.FAMILIES[f][0], {}).get("ops"):
            mcols[[h for h, _ in mcols].index(f)] = (f, real[support.FAMILIES[f][0]])
    rcols = [(REAL_SHORT.get(t, t), real.get(t) if real.get(t, {}).get("ops") else None) for t in REAL_ORDER]
    n_real = sum(1 for _, r in rcols if r)
    jobs = sorted({str(r["job"]) for _, r in rcols if r and r.get("job")})
    notes = {}
    out = [HEADER.format(n_ops=len(ops), n_fam=len(mcols), n_real=n_real, n_cpu=sum(1 for f in mcols if not support.FAMILIES[f[0]][1]),
                         n_gpu=sum(1 for f in mcols if support.FAMILIES[f[0]][1]), jobs=" / ".join(jobs) or "?",
                         not_loaded="".join(f" {REAL_SHORT.get(t, t)} did not load, so its column is empty." for t in REAL_ORDER
                                            if real.get(t, {}).get("load_error")))]
    out += ["## Legend", "", "Each cell holds one outcome. A superscript points to the exact message under "
            "[Refusal and failure messages](#refusal-and-failure-messages).", ""] + legend(mcols + rcols, ops) + [""]
    out += ["## Families", "", "Each row is one family's tiny model. The refused column names every op the family refuses; "
            "all other ops run on it.", ""] + families(mcols, real, ops) + [""]
    out += ["### Real checkpoints against their tiny models", "", "A real checkpoint usually gives the same outcome as the "
            "tiny model of its family. The table lists every op where it does not.", ""] + real_vs_tiny(mcols, real, ops) + [""]
    out += ["## Tiny random models: every op on every family", "",
            "One random-weight model per family, fp32. CPU columns: `tests/test_lab_support.py::test_support[<column>]`, results in "
            "`docs/bench/support/mock_<column>.json`. fla columns: the GPU job, results in `docs/bench/support/real_mock-fla-*.json`.", ""]
    out += table(mcols, ops, notes) + [""]
    out += ["## Real checkpoints: every op on every checkpoint", "",
            f"GPU job {' / '.join(jobs) or '?'}, one A100, fp32. Results in `docs/bench/support/real_<model>.json`.", ""]
    out += table(rcols, ops, notes) + [""]
    out += ["## Counts per column", ""] + counts(mcols + rcols, ops) + [""]
    out += ["## What each identity check tests", "", "An op is `ok` when this identity holds (`support.IDENT`). Ops without an "
            "entry have no identity and show as `run`. The example is the first recorded result.", "",
            "| op | identity checked | example result |", "|---|---|---|"]
    for op in ops:
        if op in support.IDENT:
            ex = next((r["ops"][op].get("identity") for _, r in mcols + rcols if r and r["ops"].get(op, {}).get("identity")), "")
            ex = ex[:140].replace("|", "\\|")  # a bare | would split the markdown cell
            out.append(f"| `{op}` | {IDENT_TEXT.get(op, '')} | {ex} |")
    out += ["", FOOTER, "## Refusal and failure messages", ""]
    for (op, msg), i in sorted(notes.items(), key=lambda x: x[1]):
        out.append(f"{i}. `{op}`: {msg}")
    # (mock_fla_*.json only say that fla needs CUDA; those columns come from the GPU job, so they are not listed here)
    load = ["- `{}`: {}".format(t, re.sub(r"\s+", " ", r["load_error"])[:200]) for t, r in real.items() if r.get("load_error")]
    if load:
        out += ["", "## Not checked", "", "These checkpoints did not load on the GPU machine, so their columns are empty.", ""] + load
    OUT.write_text("\n".join(out) + "\n")
    print(f"wrote {OUT} ({len(ops)} ops)")


IDENT_TEXT = {
    "run": "prefix self-patch (resid, layer 0, positions where p == q) leaves the metric unchanged",
    "patch_sweep": "prefix patch: recovery 0; complete layer-0 residual patch: recovery 1",
    "head_sweep": "every head patched at the shared prefix: recovery 0",
    "atp": "AtP estimate at the shared prefix: 0", "path_patch": "sender patched at the shared prefix: recovery 0",
    "path_sweep": "senders at the shared prefix: recovery 0", "head_part_patch": "each part (pattern / value / query / key / output) at the shared prefix: change 0",
    "kernel_sweep": "kernel q patched at the shared prefix: recovery 0",
    "state_sweep": "removing an empty entry set: change 0",
    "dla": "sum of head + MLP contributions + embedding term (+ LayerNorm const) = logit difference (frozen final norm)",
    "lens": "last-layer lens = the model's metric (lens rounds to 3 decimals: tol 1e-3)",
    "lens_fit": "tuned lens at its identity init (steps=0) = logit lens",
    "dir_project": "proj(p) - proj(q) on diffmeans(p, q) = its norm", "attn": "softmax layers: attention mass over all positions = 1",
    "qk_attrib": "recomputed scores = model scores; softmax of them = eager attention (verify=true); every key of the last "
                 "token on the last layer: summed components = the model's own pre-softcap logit (read from its eager softmax / "
                 "tanh input), mass = its attention weight, masked keys None",
    "head_sources": "softmax: sum A = 1, recomputed head output = captured, source weights = the model's eager attention; "
                    "recurrent: sum_j a v = o_t and DLA sum = actual",
    "head_qk": "src / dst as the only tokens of a row (offset apart) at layer 0: logits = the model's own pre-softcap logits",
    "composition": "folded W_Q / W_K / W_V / W_O reproduce the model's q / k / v / (post-norm) o paths up to per-position "
                   "RMS scalars (the scores are invariant to them)",
    "das": "training path (hand-written decoder layers) = engine forward for no interchange, the full patch and the "
           "learned subspace",
    "state_attn": "implicit-attention reconstruction rel err", "head_stats": "implicit-attention reconstruction rel err",
    "generate": "same text as run(generate=3)", "dataset_eval": "one-item dataset mean = run metric",
    "diff_run": "zero-diff fine-tune (the model itself): per-layer residual change 0",
    "ctx_positions": "moves=[] gives the plain context's metric", "edit_import": "export + rollback + import of a zero-delta edit: reproduced, log-probs = base",
    "edit_rollback": "bit-exact base after a 0.5-scale edit", "weights_reset": "log-probs = base after a 0.5-scale legacy edit",
    "weights_edit": "zero-delta (factor 1) edit: log-probs = base bit-exactly", "edit_apply": "zero-delta (factor 1) edit: log-probs = base bit-exactly",
    "edit_lstsq": "least-squares edit fitted to a zero target: log-probs = base",
    "edit_from_model": "the model itself as the fine-tune: log-probs = base", "edit_check_inert": "zero-delta session reported inert",
    "edit_export_lora": "LoRA reload + merge reproduces the edit (verify)", "edit_ivs": "delta ivs of a zero-delta edit leave the metric unchanged",
    "edit_head_dir": "pos_ctxs == neg_ctxs gives a zero direction", "dir_cos": "cos(d, d) = 1",
    "controls": "controls which=patch passes (src == dst identities, complete patch = source)",
}

HEADER = """<!-- Generated by scripts/gen_support_matrix.py from docs/bench/support/*.json. Edit the generator, not this file. -->

# Support matrix

interpctl runs each of its {n_ops} ops on a tiny random-weight model of {n_fam} model families and on {n_real} real
checkpoints. Where an op has an exact identity, the run also checks it. This page lists the outcome for every op on every
model.

## How the families are tested

The support harness (`src/interpctl/support.py`) calls every op the server registers with minimal valid arguments
(`support.CASES`). Where the op has an identity, such as zero recovery when a source context is patched into itself, the
harness checks it (`support.IDENT`, listed under [What each identity check tests](#what-each-identity-check-tests)).

The harness also checks that each op leaves the model as it found it. After every op it rolls back any weight edit, checks
that no hook is left on the model, and compares the clean log-probs with those recorded before the op. Any difference
marks the op `BROKEN`.

Tiny models cover every family. Each is a random-weight model of a few layers, run in fp32. The {n_cpu} CPU families run
in `tests/test_lab_support.py`, so a change that alters an outcome fails the test suite. The {n_gpu} fla families need CUDA
and run in the GPU job.

Real checkpoints run in the same harness on one A100 in fp32 (GPU job {jobs}, `scripts/support_real.py` through
`examples/cluster/support.sbatch`), with torch 2.15, transformers 5.22.1, nnsight 0.8.4 and nnterp 2.0.0, plus fla 0.6.0
for the fla models. Gemma-2 is the instruction-tuned checkpoint.{not_loaded}

The harness tests correctness of each op on short inputs. It uses two or three contexts of a few tokens
(`support.setup`), so cost at scale, multi-token metrics, chat templates of real tokenizers and bf16 are outside its scope.
"""

FOOTER = """## Family-specific behaviour

The head-math ops recompute the attention block by hand (`headmath.py`, arch flag `head_math`). `composition`, `das`,
`head_qk`, `head_sources` and `qk_attrib` read the q/k norms, biases, score scale, softcap, sliding-window mask and sandwich
norms from the model, and check their result against the model's own eager attention logits and weights. They run on
Qwen3, Llama, Gemma-2, Mistral and Qwen2 and refuse other model types. `tests/test_lab_headmath.py` adds random norm
weights, llama3 RoPE scaling, attention biases, a 5-token Gemma-2 sliding window and a strong softcap.

On Gemma-2 three head-math ops report different quantities. `qk_attrib` and `head_qk` decompose the attention
logit before the softcap, while attention masses and the softmax check use the capped logit. `head_sources` reports no
per-source DLA, because a norm sits between each head and the residual stream. In `qk_attrib`, the contributions of earlier
heads are shares of the post-norm write with the norm's 1/rms frozen.

Gemma-2 and OLMo-2 guard the ops that assume each layer adds its raw output to the residual stream. Both normalise
attention and MLP outputs before the residual add, so `dla`, `path_patch`, `path_sweep` and `edit_head_dir space=resid`
refuse on them. On Gemma-2, `head_part_patch` applies the attention logit softcap in its attention override.

A norm can cancel a weight edit, and `edit_check_inert` reports such an edit. Gemma-2's post-attention RMSNorm cancels a
uniform scale of a whole `o_proj`. Qwen3's q_norm cancels a scale of one head's `q_proj` rows. `tests/test_lab_support.py`
checks both.

`diff_run` and `edit_from_model` refuse on Qwen3.5-0.8B and GDN-1.3B. The harness loads the checkpoint as its own
fine-tune, and some tensor names in these checkpoints match no parameter of the loaded model. The ops refuse such a
checkpoint by default, and `strict=false` skips the unmatched tensors.

`ablate_sweep` has no identity check. Mean ablation averages over every position of the `over` contexts, so ablating a
context with its own mean changes it.

On fla Gated DeltaNet models, the gradient ops (`atp`, `attrib`, `dir_jlens`, `dir_optimize`, `write_gain`) run the
torch reference delta rule instead of fla's chunk kernel, whose backward needs more shared memory than an A100 has at head
dimension 256. The reference gradient matches a float64 computation to 2e-7 relative error.
"""


def fetch_config(src: str) -> dict:
    """config.json of a Hub repo (one download; a gated repo needs HF_TOKEN) or of a local directory / file."""
    p = Path(src).expanduser()
    if p.is_dir():
        p = p / "config.json"
    if p.is_file():
        return json.loads(p.read_text())
    if p.suffix == ".json" or src.startswith((".", "/", "~")):
        raise SystemExit(f"--add: {src} is not a config.json file or a directory holding one")
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError

    try:
        return json.loads(Path(hf_hub_download(src, "config.json")).read_text())
    except GatedRepoError:
        raise SystemExit(f"--add: {src} is gated. Accept its license on the Hub and set HF_TOKEN (or run `hf auth login`)") from None
    except RepositoryNotFoundError:
        raise SystemExit(f"--add: no Hub repo {src!r} (or it is private: set HF_TOKEN)") from None
    except (HfHubHTTPError, OSError) as x:
        raise SystemExit(f"--add: cannot fetch {src}/config.json: {x}") from None


def add(spec: str, about: str | None, config_dir: Path) -> int:
    """--add COL=SRC: shrink SRC's config into config_dir/COL.json, run the harness on it (CPU), write mock_COL.json,
    regenerate the matrix and print a summary. Returns the exit code (1 if any op crashed or failed its identity)."""
    from transformers import AutoTokenizer

    from interpctl import support
    from interpctl._util import MOCK_TOKENIZER

    col, eq, src = spec.partition("=")
    if not eq or not col or not src:
        raise SystemExit(f"--add {spec!r}: use COL=HUB_ID or COL=LOCAL_PATH (e.g. gemma3=google/gemma-3-1b-it)")
    try:
        support.check_tiny_column(col)  # before anything is written: a bad file in tiny_configs/ breaks discovery
    except ValueError as x:
        raise SystemExit(f"--add: {x}") from None
    raw = fetch_config(src)
    try:
        cfg = support.shrink_config(raw, AutoTokenizer.from_pretrained(MOCK_TOKENIZER), source=src,
                                    about=about or f"{raw.get('model_type', '?')} (from {src})")
    except ValueError as x:
        raise SystemExit(f"--add {col}: {x}") from None
    config_dir.mkdir(parents=True, exist_ok=True)
    path = config_dir / f"{col}.json"
    before = path.read_text() if path.exists() else None
    path.write_text(json.dumps(cfg, indent=1) + "\n")
    try:
        support.register_tiny(col, path)
        res = run_local([col])[col]
        render()
    except BaseException:  # leave tiny_configs/ as it was: a half-added column would be discovered on every import
        if before is None:
            path.unlink(missing_ok=True)
            for reg in (support.TINY, support.FAMILIES, support.ABOUT):
                reg.pop(col, None)
        else:
            path.write_text(before)
        raise
    ops = registry()
    st = Counter(cell_status(res, op) for op in ops)
    bad = [f"`{op}` ({cell_status(res, op)})" for op in ops if cell_status(res, op) in ("crash", "broken", "check_error", "no_case")]
    print(f"\n{col} ({cfg['model_type']}, from {src}): of {len(ops)} ops, {st['ok']} ran with their identity check holding, "
          f"{st['ran']} ran with no identity check, {st['refused'] + st['guarded']} refused ({refused_text(res, [op for op in ops if cell_status(res, op) in ('refused', 'guarded')])}), and "
          f"{len(bad)} failed{' (' + ', '.join(bad) + ')' if bad else ''}. Wrote {path}, {DATA / f'mock_{col}.json'} and {OUT}."
          + (" Fix or explain the failures before opening a PR." if bad else
             " Commit the three files with the PR (checklist in docs/adding_a_model.md)."))
    return 1 if bad else 0


def main():
    global DATA, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs="*", default=None, help="families to run locally (no names: every family)")
    ap.add_argument("--add", metavar="COL=HUB_ID", help="add a tested family: shrink the config of HUB_ID (or a local directory / "
                    "config.json) into tiny_configs/COL.json, run the harness on it, write mock_COL.json, regenerate the matrix")
    ap.add_argument("--about", help="with --add: one line on what sets the family apart (the matrix's family table)")
    ap.add_argument("--out-dir", type=Path, default=DATA, help=f"harness results (mock_*.json, real_*.json); default {DATA.relative_to(ROOT)}")
    ap.add_argument("--matrix", type=Path, default=OUT, help=f"the rendered matrix; default {OUT.relative_to(ROOT)}")
    ap.add_argument("--config-dir", type=Path, default=None, help="with --add: where COL.json goes; default src/interpctl/tiny_configs")
    a = ap.parse_args()
    DATA, OUT = a.out_dir, a.matrix
    if a.add:
        from interpctl import support

        sys.exit(add(a.add, a.about, a.config_dir or support.TINY_DIR))
    if a.run is not None:
        from interpctl import support

        run_local(a.run or list(support.FAMILIES))
    render()


if __name__ == "__main__":
    main()
