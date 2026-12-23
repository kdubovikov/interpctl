"""Support harness: run every lab op on one model with minimal valid arguments and record pass / refused (LabError) /
crash (any other exception), plus a no-op / identity check per op where one exists. tests/test_lab_support.py runs it on
tiny random models; scripts/gen_support_matrix.py turns the JSON results into docs/support_matrix.md;
scripts/support_real.py runs it on real checkpoints (a GPU machine).

Every op the engine exposes (`op_*`, the server's registry) must have an entry in CASES, so the matrix cannot drift: a new op
without a case is reported as `no_case` and fails the test. A case is fn(e, S) -> args (it may make prerequisite calls);
an identity check is fn(e, S, result) -> (ok, detail). Shared fixtures (S): contexts p / q of equal length that differ only
in the span `x` (q = p with x's first token swapped), p2 / q2 likewise, and the metric `M` (suffix "" so the readout sits on
the last context token: a full residual patch at layer 0 is complete).

Statuses: ok (ran; identity checked and held), ran (ran; no identity available), broken (ran, but the identity failed or the
op leaked state: hooks left on the model or the clean log-probs changed after its own cleanup), refused (LabError: the clean
refusal), crash (any other exception), no_case. A refusal raised during a case's setup is recorded with `in_setup`."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import tempfile
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import torch

# the swapped word sits near the end, so p and q differ clearly at the readout (recurrent mocks decay fast) and most positions
# lie in the shared prefix used by the identity patches
TEXT = "The box on the table holds a small key and an apple. Question: is the apple red? Answer:"
TEXT2 = "The bag near the door holds an old coin and a cup. Question: is the cup blue? Answer:"
M = {"suffix": "", "a": " yes", "b": " no"}
TOL = 1e-4  # fp32 CPU identity tolerance on log-prob / logit numbers (GPU: _tol)


# ---------------------------------------------------------------------------------------------------- fixtures
def _pair(e, a, b, text, word, swap):
    """ctx a from text (span x = word) and b = a with x's first token replaced by swap's first token (equal length)."""
    r = e.call("ctx_add", {"name": a, "text": text, "spans": {"x": word, "pre": [0, 2]}, "metric": M})
    s, t = r["spans"]["x"]
    ids = list(e._get_ctx(a)["ids"])
    ids[s] = e._enc(swap)[0]
    e.call("ctx_add", {"name": b, "ids": ids, "spans": {"x": [s, t], "pre": [0, 2]}, "metric": M})
    return s


def setup(e) -> dict:
    """Shared contexts and helpers; also the reference clean log-probs used by the leak check."""
    S = {"x0": _pair(e, "p", "q", TEXT, " red", " green")}
    _pair(e, "p2", "q2", TEXT2, " blue", " black")
    S["T"] = len(e._get_ctx("p")["ids"])
    S["lp0"] = lp_all(e, "p")
    S["hooks0"] = n_hooks(e)
    e.allow_trace = True  # the `trace` op is off unless the server is started with --allow-trace
    S["tmp"] = Path(tempfile.mkdtemp(prefix="lab_support_"))
    return S


def lp_all(e, ctx) -> torch.Tensor:
    """Next-token log-probs at every position of ctx under the current weights (no ivs)."""
    ids = e._get_ctx(ctx)["ids"]
    lp, _ = e._forward([ids], [[]], lp_pos=[list(range(len(ids)))])
    return lp[0]


def n_hooks(e) -> int:
    return sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in e.hf.modules())


def maxdiff(a, b) -> float:
    return float((a.float() - b.float()).abs().max())


def _oproj_name(e, l=0) -> str:
    """Parameter name of layer l's output projection (family independent)."""
    mod = e._oproj(l)
    return next(n for n, m in e.hf.named_modules() if m is mod) + ".weight"


def _mlp_down(e, l=0):
    m = e.arch.mlp[l]
    if m is None:
        return None
    for nm in ("down_proj", "fc2", "value"):  # HF gated MLP, fla GatedMLP (down_proj), RWKV-7 ffn (value)
        if hasattr(m, nm):
            mod = getattr(m, nm)
            return next(n for n, x in e.hf.named_modules() if x is mod) + ".weight"
    return None


def _session(e, name="z", factor=1.0, head=0):
    """Open a session with one scale edit of layer 0's o_proj columns of `head` (factor 1.0 = a zero-delta edit)."""
    e.call("edit_begin", {"name": name})
    e.call("edit_apply", {"name": name, "kind": "scale", "param": _oproj_name(e), "cols": f"0:{e._hd(0)}", "factor": factor})


def _save_self(e, S) -> str:
    """A copy of the loaded model on disk (a 'fine-tune' with zero diff) for edit_from_model."""
    d = S["tmp"] / "self_ckpt"
    if not (d / "config.json").exists():
        try:
            if Path(e.model_name).exists() or "/" in e.model_name and not e.model_name.startswith("mock"):
                return e.model_name  # a real checkpoint: reuse it (same weights, zero diff)
        except OSError:
            pass
        e.hf.save_pretrained(d)
    return str(d)


def _claim_args(e, S) -> dict:
    """A one-prediction claim on a fresh two-item dataset whose texts no other case uses (ctx_add and
    dataset_from_contexts do not count as looking, so the held-out rule holds whatever ran before)."""
    if "cl" not in e.datasets:
        for n, w in (("cl_a", " blue"), ("cl_b", " white")):
            e.call("ctx_add", {"name": n, "text": f"The jar by the window holds a{w} marble. Question: is it blue? Answer:", "metric": M})
        e.call("dataset_from_contexts", {"name": "cl", "ctxs": ["cl_a", "cl_b"], "sources": ["s0", "s1"]})
    return {"name": "c", "statement": "support", "heldout": "cl", "predictions": [
        {"id": "p1", "op": "run", "args": {"ctx": "{ctx}"}, "measure": "metric", "compare": ">=", "threshold": -1e9, "aggregate": "mean"}]}


# ---------------------------------------------------------------------------------------------------- cases
def _hs_args(e, S):
    x = S["x0"]
    return {"ctxs": ["p", "q"], "layers": [0], "entries": [[x], [x - 1]], "queried": 0, "bounds": False}


BEFORE = "before:x"  # positions where p and q are identical (the shared prefix): patching there must change nothing

CASES = {
    # ---- look / bookkeeping
    "info": lambda e, S: {},
    "precision": lambda e, S: {},
    "ctx_add": lambda e, S: {"name": "_t", "text": "hello world"},
    "ctx_show": lambda e, S: {"name": "p"},
    "note": lambda e, S: {"text": "support harness"},
    "journal": lambda e, S: {"n": 1},
    "run": lambda e, S: {"ctx": "q", "ivs": [{"kind": "patch", "site": "resid", "layer": 0, "pos": BEFORE, "src": "p"}],
                         "precision": "full"},
    "generate": lambda e, S: {"ctx": "p", "n": 3},
    "compare": lambda e, S: {"ctxs": ["p", "q"]},
    # ---- where / which components (identity: patching where src == dst changes nothing)
    "patch_sweep": lambda e, S: {"src": "p", "dst": "q", "layers": [0, e.L - 1], "pos": [BEFORE, "all"], "precision": "full"},
    "head_sweep": lambda e, S: {"src": "p", "dst": "q", "pos": BEFORE, "layers": [0], "top": 1000, "precision": "full"},
    "ablate_sweep": lambda e, S: {"ctx": "p", "layers": [0], "top": 3},
    "atp": lambda e, S: {"src": "p", "dst": "q", "site": "head", "pos": BEFORE, "top": 1000, "precision": "full"},
    "attrib": lambda e, S: {"ctx": "p", "spans": ["x"]},
    "attn": lambda e, S: {"ctx": "p", "layers": [0], "spans": ["x"]},
    "dla": lambda e, S: {"ctx": "p", "precision": "full"},
    "lens": lambda e, S: {"ctx": "p", "layers": [e.L - 1], "precision": "full"},
    "lens_fit": lambda e, S: {"kind": "tuned", "steps": 0, "n_prompts": 2},
    "head_part_patch": lambda e, S: {"src": "p", "dst": "q", "heads": [[0, 0]], "pos": BEFORE, "precision": "full"},
    "head_sources": lambda e, S: {"ctx": "p", "layer": 0, "head": 0, "precision": "full"},
    "qk_attrib": lambda e, S: {"ctx": "p", "layer": 0, "head": 0, "verify": True},
    "path_patch": lambda e, S: {"src": "p", "dst": "q", "senders": [[0, 0]], "receivers": "logits", "sender_pos": BEFORE,
                                "precision": "full"},
    "path_sweep": lambda e, S: {"src": "p", "dst": "q", "receivers": "logits", "senders": [[0, 0], [0, 1]], "sender_pos": BEFORE,
                                "precision": "full"},
    "composition": lambda e, S: {"top": 3},
    "head_qk": lambda e, S: {"layer": 0, "head": 1, "dst": [" red", " apple"], "src": [" box", " red"], "offset": 3, "precision": "full"},
    "head_ov": lambda e, S: {"layer": 0, "head": 0, "tokens": [" red"]},
    "neuron": lambda e, S: {"layer": 0, "index": 0},
    # ---- representations
    "dir_diffmeans": lambda e, S: {"name": "dm", "pos_ctxs": ["p"], "neg_ctxs": ["q"], "layer": 0},
    "dir_tokens": lambda e, S: {"name": "dt", "a": " yes", "b": " no"},
    "dir_save": lambda e, S: {"name": "ds", "vector": [1.0] + [0.0] * (e.d - 1)},
    "dir_project": lambda e, S: (e.call("dir_diffmeans", {"name": "dm", "pos_ctxs": ["p"], "neg_ctxs": ["q"], "layer": 0, "pos": "x"}),
                                 {"dir": "dm", "ctxs": ["p", "q"], "layer": 0, "pos": "x", "precision": "full"})[1],
    "dir_cos": lambda e, S: (e.call("dir_tokens", {"name": "dt", "a": " yes", "b": " no"}), {"a": "dt", "b": "dt", "precision": "full"})[1],
    "dir_vocab": lambda e, S: (e.call("dir_tokens", {"name": "dt", "a": " yes", "b": " no"}), {"dir": "dt", "k": 3})[1],
    "dir_show": lambda e, S: (e.call("dir_tokens", {"name": "dt", "a": " yes", "b": " no"}), {"name": "dt"})[1],
    "dir_jlens": lambda e, S: (e.call("lens_fit", {"kind": "jacobian", "n_prompts": 1, "n_probes": 2}),
                               {"name": "jl", "token": " yes", "layer": e.L - 1})[1],
    "dir_optimize": lambda e, S: (e.call("dataset_from_contexts", {"name": "dso", "ctxs": ["p", "q", "p2", "q2"], "metric": M}),
                                  {"name": "do", "dataset": "dso", "layer": 0, "steps": 2, "norm": 1.0})[1],
    "dir_lda": lambda e, S: {"name": "dl", "pos_ctxs": ["p", "p2"], "neg_ctxs": ["q", "q2"], "layer": 0, "pos": "all"},
    "write_gain": lambda e, S: {"layer": 0, "name": "wg", "ctx": "p"},
    "dataset_acts": lambda e, S: (e.call("dataset_from_contexts", {"name": "df", "ctxs": ["p", "q"], "metric": M}),
                                  {"dataset": "df", "layer": 0})[1],
    "unembed_dir": lambda e, S: {"name": "ud", "tokens": [" yes"], "minus": [" no"]},
    "probe_train": lambda e, S: {"name": "pt", "pos_ctxs": ["p", "p2"], "neg_ctxs": ["q", "q2"], "layer": 0, "pos": "all", "cv": 2,
                                 "n_perm": 1},
    "das": lambda e, S: {"name": "da", "pairs": [["p", "q"], ["p2", "q2"]], "layer": 0, "pos": "x", "steps": 2, "n_random": 1},
    "eraser_fit": lambda e, S: {"name": "er", "pos_ctxs": ["p", "p2"], "neg_ctxs": ["q", "q2"], "layer": 0, "pos": "all"},
    "verbalize": lambda e, S: {"ctx": "p", "layer": 0, "n": 2},
    "cand_logprobs": lambda e, S: {"prompt": TEXT, "candidates": [" yes", " no"]},
    "mlp_cov": lambda e, S: {"name": "mc", "layer": 0, "texts": [TEXT, TEXT2]},
    "mlp_key": lambda e, S: {"layer": 0, "text": TEXT, "subject": " apple"},
    # ---- positions
    "ctx_positions": lambda e, S: {"name": "p_id", "base": "p", "moves": []},
    "ctx_positions_show": lambda e, S: {"name": "p"},
    # ---- weight space / edits (identity: a zero-delta edit changes no log-prob)
    "weights_edit": lambda e, S: {"param": _oproj_name(e), "op": "scale", "index": [0], "factor": 1.0},
    "weights_reset": lambda e, S: (e.call("weights_edit", {"param": _oproj_name(e), "op": "scale", "index": [0], "factor": 0.5}), {})[1],
    "edit_begin": lambda e, S: {"name": "z"},
    "edit_apply": lambda e, S: (e.call("edit_begin", {"name": "z"}),
                                {"name": "z", "kind": "scale", "param": _oproj_name(e), "cols": f"0:{e._hd(0)}", "factor": 1.0})[1],
    "edit_status": lambda e, S: (_session(e), {})[1],
    "edit_head_dir": lambda e, S: {"name": "hd", "layer": 0, "head": 0, "pos_ctxs": ["p"], "neg_ctxs": ["p"], "precision": "full"},
    "edit_rollback": lambda e, S: (_session(e, factor=0.5), {"name": "z"})[1],
    "edit_keep": lambda e, S: (_session(e), {"name": "z", "force": True})[1],
    "edit_export": lambda e, S: (_session(e), {"name": "z", "path": str(S["tmp"] / "ex_export"), "overwrite": True})[1],
    "edit_import": lambda e, S: (_session(e), e.call("edit_export", {"name": "z", "path": str(S["tmp"] / "ex_imp"), "overwrite": True}),
                                 e.call("edit_rollback", {"name": "z"}), {"path": str(S["tmp"] / "ex_imp")})[3],
    "edit_check_inert": lambda e, S: (_session(e), {"name": "z", "ctxs": ["p"]})[1],
    "edit_eval": lambda e, S: (_session(e), e.call("dataset_from_contexts", {"name": "dg", "ctxs": ["p", "q"], "metric": M}),
                                       {"name": "z", "dataset": "dg", "neutral": False, "capability": False, "generate": False,
                                        "n_boot": 10, "precision": "full"})[2],
    "edit_lstsq": lambda e, S: (e.call("edit_begin", {"name": "z"}), e.call("dir_save", {"name": "ls_dir", "vector": [1.0] + [0.0] * (e.d - 1)}),
                                {"name": "z", "param": _oproj_name(e), "ctxs": ["p", "q"], "lam": 0.1,
                                 "target": {"kind": "dir", "dir": "ls_dir", "coeff": 0.0}})[2],  # a zero target: dW = 0
    "edit_from_model": lambda e, S: {"src": _save_self(e, S), "name": "fm"},
    "diff_run": lambda e, S: (e.call("edit_from_model", {"src": _save_self(e, S), "name": "fm"}), {"ctxs": ["p"], "precision": "full"})[1],
    "edit_export_lora": lambda e, S: (_session(e, factor=0.5), {"path": str(S["tmp"] / "lora"), "rank": e._hd(0), "tol": 1e-3, "overwrite": True})[1],
    "edit_ivs": lambda e, S: (_session(e), e.call("edit_export", {"name": "z", "path": str(S["tmp"] / "ex_ivs"), "overwrite": True}),
                              e.call("edit_rollback", {"name": "z"}), {"src": str(S["tmp"] / "ex_ivs"), "prefix": "zi"})[3],
    # ---- generic eval
    "metric_add": lambda e, S: {"name": "mm", "spec": M},
    "metric_show": lambda e, S: {},
    "dataset_add": lambda e, S: {"name": "da1", "items": [TEXT, TEXT2]},
    "dataset_from_contexts": lambda e, S: {"name": "df", "ctxs": ["p", "q"], "metric": M},
    "dataset_show": lambda e, S: (e.call("dataset_from_contexts", {"name": "df", "ctxs": ["p", "q"], "metric": M}), {"name": "df"})[1],
    "dataset_drop": lambda e, S: (e.call("dataset_from_contexts", {"name": "df", "ctxs": ["p", "q"], "metric": M}), {"name": "df"})[1],
    "dataset_eval": lambda e, S: (e.call("dataset_from_contexts", {"name": "df", "ctxs": ["p"], "metric": M}),
                                  {"dataset": "df", "n_boot": 10, "precision": "full"})[1],
    # ---- claims / controls
    "claim_register": _claim_args,
    "claim_test": lambda e, S: (e.call("claim_register", _claim_args(e, S)), {"name": "c", "n_boot": 10})[1],
    "claims": lambda e, S: {},
    "controls": lambda e, S: {"which": "patch", "src": "p", "dst": "q"},
    "null_test": lambda e, S: {"op": "run", "args": {"ctx": "q", "ivs": [{"kind": "patch", "site": "resid", "layer": 0, "pos": BEFORE, "src": "p"}]},
                               "measure": {"minus": ["metric_intervened", "metric"], "abs": True}, "draws": 2, "precision": "full"},
    "trace": lambda e, S: {"code": "result = int(input_ids.shape[1])", "ctx": "p"},
    # ---- linear-attention ops
    "kernel_sweep": lambda e, S: {"src": "p", "dst": "q", "arg": "q", "pos": BEFORE, "heads": [[0, 0]], "precision": "full"},
    "state_attn": lambda e, S: {"ctx": "p", "layer": _rec_layer(e), "head": 0, "precision": "full"},
    "head_stats": lambda e, S: {**_hs_args(e, S), "layers": [_rec_layer(e)]},
    "state_sweep": lambda e, S: {"ctx": "p", "entries": [], "layers": [_rec_layer(e)], "precision": "full"},
    "conv_sweep": lambda e, S: {"ctx": "p", "layers": [_rec_layer(e)], "taps": [0]},
    "write_strength": lambda e, S: {"ctx": "p", "bins": 4},
}


def _rec_layer(e) -> int:
    """First recurrent layer (0 on uniform models; the first non-softmax layer of a hybrid)."""
    return next((l for l, k in enumerate(e.arch.kind) if k != "softmax"), 0)


# ---------------------------------------------------------------------------------------------------- identities
def _tol(e) -> float:
    """Identity tolerance on a metric (log-prob) change: fp32 CPU 1e-4; GPUs add batch-shape noise (rows of different batch
    sizes / prefix-reuse splits run different kernels: up to ~3e-4 measured on an A100 at 1-2B parameters)."""
    return TOL if str(e.device) == "cpu" else 5e-4


def _rec_zero(vals, r, e=None):
    """Patches where src == dst: the metric change (recovery x (m_src - m_dst)) must be ~0. Judged on the raw change, not the
    recovery ratio, which divides by a denominator that can be small."""
    den = abs(r["m_src"] - r["m_dst"]) if "m_src" in r and "m_dst" in r else 1.0
    if den <= 1e-6:
        return None, f"no identity: m_src == m_dst ({den:.1e}), the recovery ratio is undefined"
    v = np.asarray([x for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x))], float)
    raw = float(np.abs(v).max()) * den if len(v) else float("nan")
    tol = TOL if e is None else _tol(e)
    return (len(v) > 0 and raw <= tol), f"max |metric change| = {raw:.2e} (max |recovery| {float(np.abs(v).max()) if len(v) else float('nan'):.2e}; patch where src == dst)"


def _flat_heads(rows, k=2):
    return [r[k] for r in rows]


def _same_lp(e, S, tol=0.0):
    d = maxdiff(lp_all(e, "p"), S["lp0"])
    return d <= tol, f"max |d logp| = {d:.2e} vs base (zero-delta edit)"


def _id_patch_sweep(e, S, r):
    rec = np.asarray(r["recovery"], float)  # layers x [before:x, all]
    den = abs(r["m_src"] - r["m_dst"])
    if den <= 1e-6:  # patch_sweep returns nan recoveries then
        return None, f"no identity: m_src == m_dst ({den:.1e}), the recovery ratio is undefined"
    pre, full = float(np.abs(rec[:, 0]).max()) * den, abs(rec[0, 1] - 1) * den
    ok = pre <= _tol(e) and full <= _tol(e)
    return ok, f"prefix patch max |metric change| = {pre:.2e}; full layer-0 patch: |m - m_src| = {full:.2e} (rec {rec[0, 1]:.6f})"


def _id_dla(e, S, r):
    """sum of head + MLP contributions + embedding term (+ const) = the logit difference (frozen final norm)."""
    c = e._get_ctx("p")
    ta, tb = e._enc(M["a"])[0], e._enc(M["b"])[0]
    _, got = e._forward([c["ids"]], [[]], capture={"resid": [e.L - 1]})
    u, const = e._final_u((e.W_U[ta] - e.W_U[tb]).float().cpu(), got["resid"][e.L - 1][0, -1])
    emb = e.arch.embed(torch.tensor([c["ids"][-1]], device=e.device))
    pn = getattr(e.layers[0], "pre_norm", None)  # fla RWKV-7: the residual stream starts from pre_norm(embedding)
    emb = (pn(emb) if pn is not None else emb)[0].float().cpu()
    tot = r["sum_heads"] + r["sum_mlps"] + float(u @ emb) + const
    err = abs(tot - r["logit_diff_actual"])
    return err <= 1e-3 * max(1.0, abs(r["logit_diff_actual"])), f"|sum(contrib) + embed + const - actual| = {err:.2e}"


def _id_lens(e, S, r):
    m = e.call("run", {"ctx": "p", "precision": "full"})["metric"]
    d = abs(r["per_layer"][0][1] - m)
    return d <= 1e-3, f"last-layer lens logit diff vs run metric: {d:.2e}"


def _id_lens_fit(e, S, r):
    t = e.call("lens", {"ctx": "p", "kind": "tuned", "precision": "full"})
    d = max(abs(a[1] - b[1]) for a, b in zip(t["per_layer"], t["control_logit"]))
    return d <= 1e-3, f"tuned lens at identity init (steps=0) vs logit lens: {d:.2e}"


def _id_dir_project(e, S, r):
    v = e.dirs["dm"]["vec"]
    d = abs((r["p"] - r["q"]) - float(v.norm()))
    return d <= 1e-3 * max(1.0, float(v.norm())), f"proj(p) - proj(q) - ||diffmeans(p, q)|| = {d:.2e}"


def _id_attn(e, S, r):
    if not all(e.arch.kind[l] == "softmax" for l in [0]):
        return None
    c = e._get_ctx("p")
    T = len(c["ids"])
    c["spans"]["_all"] = [0, T]
    try:
        rr = e.call("attn", {"ctx": "p", "layers": [0], "spans": ["_all"]})
    finally:
        c["spans"].pop("_all")
    A = np.load(rr["array"])[0, :e._nh(0), 0]
    err = float(np.abs(A - 1).max())
    return err <= 2e-3, f"attention mass over all positions - 1 (fp16 weights): {err:.2e}"


def model_logits(e, ids, layer: int) -> dict:
    """Ground truth for the head-internal ops, read from the model's own eager attention of `layer` on one row: the tensor
    that enters its softmax ('logits' [H, T, T]: capped logits + mask; masked entries are the dtype's min), the input of its
    softcap tanh times the cap ('pre' [H, T, T]: the logit before the softcap; = logits where there is no softcap), the
    attention weights ('weights') and the boolean mask ('allowed'). The softmax input and the weights are nnterp's own reads of the layer
    (`attention_scores`, `attention_probabilities`); the softcap tanh input is recorded by wrapping torch.tanh while that layer's attention
    runs (eager attention calls it by module attribute), so nothing here re-implements the attention."""
    att = e.layers[layer].self_attn
    rec, on = {}, [False]
    th0 = torch.tanh

    def th(x, *a, **k):
        if on[0] and "tanh_in" not in rec:
            rec["tanh_in"] = x[0].detach().float().cpu()
        return th0(x, *a, **k)

    def pre(m, a):
        on[0] = True

    def post(m, a, o):
        on[0] = False
    hooks = [att.register_forward_pre_hook(pre), att.register_forward_hook(post)]
    prev = e.hf.config._attn_implementation
    e.hf.set_attn_implementation("eager")
    torch.tanh = th
    try:
        with torch.inference_mode(), e.nn.trace(torch.tensor([list(ids)], device=e.device)):
            # nnterp's own reads of the layer's eager attention: the tensor entering the softmax (capped logits + mask) and its output
            sc = e.nn.layers[layer].self_attn.attention_scores.save()
            pr = e.nn.layers[layer].self_attn.attention_probabilities.save()
        rec["logits"], rec["weights"] = sc[0].detach().float().cpu(), pr[0].detach().float().cpu()
    finally:
        torch.tanh = th0
        for h in hooks:
            h.remove()
        e.hf.set_attn_implementation(prev)
    cap = getattr(att, "attn_logit_softcapping", None)
    lg = rec["logits"]
    rec["allowed"] = lg > torch.finfo(torch.float32).min / 2
    rec["pre"] = rec.pop("tanh_in") * cap if cap else lg
    return rec


def _rel(a, b) -> float:
    return float((a - b).abs().max() / max(1.0, float(b.abs().max())))


def _id_qk(e, S, r):
    """recon (internal) plus the ground truth: one query, every key a group, on the last layer (all upstream components):
    each key's score and the sums of its query-side / key-side components = the model's pre-softcap logit, its mass = the
    model's attention weight, keys the model masks give None."""
    v = r["recon"]
    a, b = v["max_abs_err_scores"] / max(1.0, v["score_scale"]), v.get("attn_max_abs_err", float("nan"))
    c = e._get_ctx("p")
    T, l, h = len(c["ids"]), e.L - 1, 1
    gt = model_logits(e, c["ids"], l)
    with torch.inference_mode():
        rr = e.op_qk_attrib("p", l, h, query=T - 1, keys=list(range(T)), detail=True, top=10 ** 6)
    err_s = err_a = 0.0
    n_masked = 0
    for k in range(T):
        g = rr["groups"][f"pos{k}"]
        if not bool(gt["allowed"][h, T - 1, k]):
            n_masked += 1
            if g["score"] is not None:
                return False, f"key {k} is masked by the model but qk_attrib scored it"
            continue
        ref = float(gt["pre"][h, T - 1, k])
        sq, sk = sum(x["value"] for x in g["query_side"]), sum(x["value"] for x in g["key_side"])
        err_s = max(err_s, *(abs(y - ref) / max(1.0, abs(ref)) for y in (g["score"], sq, sk)))
        err_a = max(err_a, abs(g["mass"] - float(gt["weights"][h, T - 1, k])))
    ok = a <= 1e-4 and b <= 1e-4 and err_s <= 1e-5 and err_a <= 1e-6
    return ok, (f"score recon rel err {a:.1e}; softmax(recomputed) vs eager {b:.1e}; vs model logits (pre-softcap): "
                f"sum of components rel err {err_s:.1e}, mass {err_a:.1e} ({n_masked} masked keys)")


def _id_head_qk(e, S, r):
    """Items as the only tokens of a row (src at 0, dst at `offset`) at layer 0: head_qk's logit = the model's own logit."""
    l, h, off = r["layer"], r["head"], int(r["offset"])
    err = 0.0
    filler = e._enc(" the")[0]
    for i, dt in enumerate(r["dst"]):
        for j, st in enumerate(r["src"]):
            ids = [e._enc(st)[0]] + [filler] * (off - 1) + [e._enc(dt)[0]]
            gt = model_logits(e, ids, l)
            ref = float(gt["pre"][h, off, 0])
            err = max(err, abs(r["logits"][i][j] - ref) / max(1.0, abs(ref)))
            if "logits_softcapped" in r:
                err = max(err, abs(r["logits_softcapped"][i][j] - float(gt["logits"][h, off, 0])) / max(1.0, abs(ref)))
    return err <= 1e-5, f"logits vs the model's layer-{l} logit on [src, .., dst] rows: rel err {err:.1e}"


def _id_composition(e, S, r):
    """The folded factors reproduce the model's own q / k / v / o paths up to the per-position RMS scalars the score is
    invariant to: for random residuals x, (x / rms(x)) W_folded^T is proportional (per position and head) to q_norm(q_proj(
    input_layernorm(x))) - bias, likewise k (k_norm) and v, and sum_h Wo_folded,h z_h to (post_attention_layernorm)(o_proj(z))
    - bias. Reported: the largest relative deviation from proportionality."""
    from . import headmath as hm

    g = torch.Generator().manual_seed(0)
    worst = 0.0
    dev = next(e.hf.parameters()).device

    def prop(a, b):  # a, b [n, m]: rel residual of b ~ c a per row
        c = (a * b).sum(-1, keepdim=True) / (a * a).sum(-1, keepdim=True)
        return float(((b - c * a).norm(dim=-1) / b.norm(dim=-1)).max())
    with torch.inference_mode():
        for l in range(e.L):
            sp, f = hm.layer(e, l), e._comp_layer(l, True)
            KV = e.hf.config.num_key_value_heads
            rep = e.H // KV
            x = torch.randn(6, e.d, generator=g)
            xn = x * torch.rsqrt((x ** 2).mean(-1, keepdim=True) + hm.norm_eps(sp.lay.input_layernorm))
            h_in = sp.lay.input_layernorm(x.to(dev, e.hf.dtype))
            for kind, lin, nm, W, nh in (("q", sp.att.q_proj, sp.q_norm, f["Wq"], e.H), ("k", sp.att.k_proj, sp.k_norm, f["Wk"][::rep], KV),
                                         ("v", sp.att.v_proj, None, f["Wv"][::rep], KV)):
                y = lin(h_in) - (lin.bias if lin.bias is not None else 0)
                y = y.view(6, nh, e.hd)
                y = (nm(y) if nm is not None else y).float().cpu()
                folded = torch.einsum("hjd,nd->nhj", W, xn)
                worst = max(worst, prop(folded.reshape(-1, e.hd), y.reshape(-1, e.hd)))
            z = torch.randn(6, e.H, e.hd, generator=g)
            o = sp.att.o_proj(z.reshape(6, -1).to(dev, e.hf.dtype))
            o = o - (sp.att.o_proj.bias if sp.att.o_proj.bias is not None else 0)
            o = (sp.post_attn(o) if sp.post_attn is not None else o).float().cpu()
            folded = torch.einsum("hdj,nhj->nd", f["Wo"], z)
            worst = max(worst, prop(folded, o))
    return worst <= 1e-5, f"folded W_Q/W_K/W_V/W_O vs the model's q/k/v/o paths (up to per-position RMS scalars): rel dev {worst:.1e}"


def _id_das(e, S, r):
    """Interchange identities of the training path (the hand-written tail of decoder layers above `layer`) against the
    engine's own forward: no interchange (Q = 0) = dst's clean metric; the full residual patch (Q = I) = the engine's
    resid patch; the learned subspace = the engine's subpatch."""
    l, pos = r["layer"], r["pos"]
    cd, cs = e._get_ctx("q"), e._get_ctx("p")
    m = e._metric(cd, M)
    Q = torch.stack([e.dirs[n]["vec"] for n in r["dirs"]], 1).float()
    with torch.inference_mode():
        plan = e._das_plan(cd, cs, m, l, pos)
        got = [float(e._plan_values([plan], l, B)[0]) for B in (torch.zeros(e.d, 1), torch.eye(e.d), Q)]
    ivs = [[], e._resolve_ivs(cd, [{"kind": "patch", "site": "resid", "src": "p", "layer": l, "pos": pos}]),
           e._resolve_ivs(cd, [{"kind": "subpatch", "src": "p", "layer": l, "pos": pos, "dirs": [Q[:, i] for i in range(Q.shape[1])]}])]
    ref = e._eval_metric(cd, m, ivs)
    err = max(abs(a - b) for a, b in zip(got, ref))
    return err <= _tol(e), (f"training path vs engine forward (no interchange / full patch / das subspace): max |d metric| {err:.1e}")


def _id_state_attn(e, S, r):
    err = r.get("recon_rel_err")
    if err is None:
        return None
    err = float(np.max(err))
    return err <= 1e-4, f"implicit-attention reconstruction rel err {err:.2e}"


def _id_head_stats(e, S, r):
    z = np.load(r["array"]) if str(r.get("array", "")).endswith(".npz") else None
    if z is None or "recon_rel_err" not in z:
        return None
    err = float(np.nanmax(z["recon_rel_err"]))
    return err <= 1e-4, f"recon rel err {err:.2e}"


def _id_head_sources(e, S, r):
    t = r["totals"]
    if "recon_rel_err" in t:  # recurrent layers: exact implicit attention (sum_j a_tj v_j = o_t) and its DLA
        d = abs(t["dla_sum"] - t["dla_actual"])
        return t["recon_rel_err"] <= 1e-4 and d <= 1e-4, f"recon rel err {t['recon_rel_err']:.1e}; |dla sum - actual| {d:.1e}"
    ok = abs(t["weight_sum"] - 1) <= 1e-4 and t["z_rel_err"] <= 1e-4 and t["contrib_rel_err"] <= 1e-4
    msg = f"sum A - 1 = {t['weight_sum'] - 1:.1e}; head output recon rel err {t['z_rel_err']:.1e}; contrib {t['contrib_rel_err']:.1e}"
    if e.arch.flags.head_math:  # HF softmax layers: every reported source weight = the model's eager attention weight
        gt = model_logits(e, e._get_ctx(r["ctx"])["ids"], r["layer"])["weights"][r["head"], r["query"][0][0]]
        da = max(abs(x["weight"] - float(gt[x["pos"]])) for x in r["tokens"] + r["top_attended"])
        ok, msg = ok and da <= 1e-6, msg + f"; weights vs the model's attention {da:.1e}"
    return ok, msg


def _id_run(e, S, r):
    d = abs(r["metric_intervened"] - r["metric"])
    return d <= _tol(e), f"|metric with prefix self-patch - clean| = {d:.2e}"


def _id_generate(e, S, r):
    ref = e.call("run", {"ctx": "p", "generate": 3})["generation"]
    return r["text"] == ref, f"generate text == run(generate=3): {r['text']!r} vs {ref!r}"


def _id_dataset_eval(e, S, r):
    m = e.call("run", {"ctx": "p", "precision": "full"})["metric"]
    d = abs(r["mean"] - m)
    return d <= _tol(e), f"|dataset mean (one item) - run metric| = {d:.2e}"


def _id_diff_run(e, S, r):
    rel = max(abs(x["rel"]) if isinstance(x, dict) else abs(x[1]) for x in r["per_layer"])
    return rel <= 1e-6, f"max per-layer rel change for a zero-diff fine-tune = {rel:.2e}"


def _id_ctx_positions(e, S, r):
    a = e.call("run", {"ctx": "p_id", "precision": "full"})["metric"]
    b = e.call("run", {"ctx": "p", "precision": "full"})["metric"]
    return abs(a - b) <= _tol(e), f"moves=[] vs plain context: {abs(a - b):.2e}"


def _id_edit_import(e, S, r):
    ok = r.get("reproduced") is True
    s = _same_lp(e, S)
    return ok and s[0], f"reproduced={r.get('reproduced')}; {s[1]}"


def _id_rollback(e, S, r):
    s = _same_lp(e, S)
    return r.get("bit_exact_base") is True and s[0], f"bit_exact_base={r.get('bit_exact_base')}; {s[1]}"


def _id_weights_reset(e, S, r):
    return _same_lp(e, S)


def _id_check_inert(e, S, r):
    return r.get("inert") is True, f"zero-delta session: inert={r.get('inert')}, max |d logp| = {r.get('max_abs_dlogp')}"


def _id_lora(e, S, r):
    v = r.get("verify") or {}
    ok = v.get("reproduced", r.get("reproduced"))
    return (bool(ok), f"verify reproduced={ok}") if ok is not None else None


def _id_edit_ivs(e, S, r):
    ivs = [{"kind": "delta", "ref": k} for k in r.get("refs", [])] or r.get("ivs")
    if not ivs:
        return None
    rr = e.call("run", {"ctx": "p", "ivs": ivs, "precision": "full"})
    d = abs(rr["metric_intervened"] - rr["metric"])
    return d <= _tol(e), f"delta ivs of a zero-delta edit: |intervened - clean| = {d:.2e}"


def _id_head_dir(e, S, r):
    return r["norm"] <= 1e-6, f"pos_ctxs == neg_ctxs gives norm {r['norm']:.2e}"


def _id_dir_cos(e, S, r):
    return abs(r["cos"] - 1) <= 1e-6, f"cos(d, d) - 1 = {r['cos'] - 1:.2e}"


def _id_controls(e, S, r):
    c = r["controls"]
    return all(v.get("passed") for v in c.values()), json.dumps({k: v.get("passed") for k, v in c.items()})


def _id_null_test(e, S, r):
    """Patching where src == dst changes nothing, whatever the weights: the observed value and every draw are ~0."""
    v = max(r["observed"], r["null"]["max"])
    return r["null"]["n_undefined"] == 0 and v <= _tol(e), f"patch where src == dst, loaded weights and {r['draws']} null draws: max |metric change| = {v:.2e}"


IDENT = {
    "run": _id_run, "patch_sweep": _id_patch_sweep,
    "head_sweep": lambda e, S, r: _rec_zero(_flat_heads(r["top"]), r, e),
    "atp": lambda e, S, r: _rec_zero(_flat_heads(r.get("top", r.get("top_heads", []))), r, e),
    "path_patch": lambda e, S, r: _rec_zero([r["recovery"]], r, e),
    "path_sweep": lambda e, S, r: _rec_zero([x[-1] for x in r.get("top", r.get("per_sender", []))], r, e),
    "head_part_patch": lambda e, S, r: (lambda v: (v <= _tol(e), f"max |metric change| of every part patched where src == dst = {v:.2e}"))(
        max(abs(x) for row in r["per_head"] for x in row["delta"].values())),
    "kernel_sweep": lambda e, S, r: _rec_zero(_flat_heads(r.get("per_head", r.get("top", []))), r, e),
    "state_sweep": lambda e, S, r: (lambda v: (v <= _tol(e), f"removing an empty entry set: max |change| = {v:.2e}"))(
        max([abs(x[-1]) for x in r.get("top", [])] or [0.0])),
    "dla": _id_dla, "lens": _id_lens, "lens_fit": _id_lens_fit, "dir_project": _id_dir_project, "attn": _id_attn,
    "qk_attrib": _id_qk, "head_sources": _id_head_sources, "head_qk": _id_head_qk, "composition": _id_composition, "das": _id_das,
    "state_attn": _id_state_attn, "head_stats": _id_head_stats, "generate": _id_generate,
    "dataset_eval": _id_dataset_eval, "diff_run": _id_diff_run,
    "ctx_positions": _id_ctx_positions, "edit_import": _id_edit_import, "edit_rollback": _id_rollback,
    "weights_reset": _id_weights_reset, "weights_edit": lambda e, S, r: _same_lp(e, S),
    "edit_apply": lambda e, S, r: _same_lp(e, S), "edit_lstsq": lambda e, S, r: _same_lp(e, S), "edit_from_model": lambda e, S, r: _same_lp(e, S),
    "edit_check_inert": _id_check_inert, "edit_export_lora": _id_lora, "edit_ivs": _id_edit_ivs, "edit_head_dir": _id_head_dir,
    "dir_cos": _id_dir_cos, "controls": _id_controls, "null_test": _id_null_test,
}


# ---------------------------------------------------------------------------------------------------- runner
def registry(e) -> list[str]:
    """Every op the server exposes (Engine op_* methods; what `interpctl help` lists)."""
    return sorted(k[3:] for k in dir(e) if k.startswith("op_"))


def cleanup(e):
    """Undo what a case may leave behind: an open edit session, legacy weight edits."""
    if getattr(e, "_edit", None) is not None:
        e.call("edit_rollback", {"name": e._edit["name"]})
    if e.orig_weights:
        e.call("weights_reset", {})


def run_one(e, S, op, judge: bool = True) -> dict:
    """Run one op's case; judge=False skips the identity check (the op only has to run: bf16 / fp16 sessions)."""
    from .engine import LabError

    rec = {"op": op}
    t0 = time.time()
    case = CASES.get(op)
    if case is None:
        return {**rec, "status": "no_case"}
    stage = "setup"
    try:
        args = case(e, S)
        stage = "call"
        res = e.call(op.split("@")[0], args)
        rec["status"] = "ran"
        chk = IDENT.get(op) if judge else None
        if chk is not None:
            stage = "identity"
            got = chk(e, S, res)
            if got is not None and got[0] is None:  # no identity on this input (e.g. src and dst score the same)
                rec["identity"] = got[1]
            elif got is not None:
                rec["identity_ok"], rec["identity"] = bool(got[0]), got[1]
                rec["status"] = "ok" if got[0] else "broken"
    except LabError as x:
        rec.update(status="refused" if stage != "identity" else "check_error", error=str(x)[:400])
        if stage == "setup":
            rec["in_setup"] = True
    except Exception as x:  # noqa: BLE001 - the point is to record every unclean failure
        rec.update(status="crash" if stage != "identity" else "check_error", error=f"{type(x).__name__}: {x}"[:400],
                   trace=traceback.format_exc()[-1200:])
        if stage == "setup":
            rec["in_setup"] = True
        if stage == "identity":
            rec["identity"] = "identity check raised"
    try:
        cleanup(e)
    except Exception as x:  # noqa: BLE001
        rec["cleanup_error"] = f"{type(x).__name__}: {x}"[:200]
    leak = []
    if n_hooks(e) != S["hooks0"]:
        leak.append(f"hooks {S['hooks0']} -> {n_hooks(e)}")
    d = maxdiff(lp_all(e, "p"), S["lp0"])
    if d > 0:
        leak.append(f"clean log-probs moved by {d:.2e} after cleanup")
    if leak:  # charged to this op; re-baseline so later ops are judged on their own
        rec["leak"] = leak
        if rec["status"] in ("ok", "ran"):
            rec["status"] = "broken"
        S["hooks0"], S["lp0"] = n_hooks(e), lp_all(e, "p")
    rec["secs"] = round(time.time() - t0, 2)
    return rec


# ---------------------------------------------------------------------------------------------------- families
# column -> (engine model name, needs). Tiny random models; "llama" is written to disk and loaded through the plain HF path.
FAMILIES = {
    "qwen3": ("mock-tiny-qwen3", ""), "gemma2": ("mock-tiny-gemma2", ""), "llama": ("@llama", ""),
    "qwen3next_linear": ("mock-linear", ""), "mamba2": ("mock-mamba2", ""), "qwen35_hybrid": ("mock-hybrid", ""),
    "fla_deltanet": ("mock-fla-delta", "fla+cuda"), "fla_gdn": ("mock-fla-gdn", "fla+cuda"),
    "fla_rwkv7": ("mock-fla-rwkv7", "fla+cuda"), "fla_transformer": ("mock-fla-transformer", "fla+cuda"),
    # families nnterp standardizes that the lab never validated: tiny random checkpoints built here (build_hf), run as they are
    "mistral": ("@mistral", ""), "qwen2": ("@qwen2", ""), "gpt2": ("@gpt2", ""), "phi3": ("@phi3", ""), "olmo2": ("@olmo2", ""),
    # + one column per src/interpctl/tiny_configs/<column>.json (register_tiny, at the end of this module): ("@tiny:<column>", "")
}
# column -> what sets the family apart (the support matrix's family table; a tiny config carries its own in "_about")
ABOUT = {
    "qwen3": "dense softmax attention with per-head q/k norms",
    "gemma2": "dense, sandwich norms, attention logit softcap, sliding-window layers",
    "llama": "dense, grouped-query attention, no q/k norms",
    "qwen3next_linear": "Qwen3-Next built from gated DeltaNet layers only",
    "mamba2": "state-space model (Mamba-2), no MLP",
    "qwen35_hybrid": "Qwen3.5: gated DeltaNet layers mixed with softmax layers",
    "fla_deltanet": "DeltaNet (fla)",
    "fla_gdn": "Gated DeltaNet (fla)",
    "fla_rwkv7": "RWKV-7 (fla)",
    "fla_transformer": "softmax transformer (fla)",
    "mistral": "dense, grouped-query attention",
    "qwen2": "dense, q/k/v biases",
    "gpt2": "learned position embeddings, LayerNorm, fused qkv projection",
    "phi3": "fused qkv projection",
    "olmo2": "norms after attention and MLP instead of before",
}


def build_llama(d: Path) -> str:
    """A random tiny Llama (GQA, no q/k norms, plain pre-norm blocks) saved with the mock tokenizer; returns its path."""
    from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

    from ._util import MOCK_TOKENIZER

    if not (d / "config.json").exists():
        tok = AutoTokenizer.from_pretrained(MOCK_TOKENIZER)
        torch.manual_seed(0)
        cfg = LlamaConfig(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
                          num_key_value_heads=2, head_dim=16, max_position_embeddings=4096, tie_word_embeddings=False,
                          pad_token_id=tok.pad_token_id)
        LlamaForCausalLM(cfg).save_pretrained(d)
        tok.save_pretrained(d)
    return str(d)


def build_hf(kind: str, d: Path) -> str:
    """A random tiny checkpoint of an HF family nnterp knows (mistral | qwen2 | gpt2 | phi3 | olmo2), 4 layers, d=64, 4 heads (2 KV heads
    where the family has GQA), saved with the mock tokenizer; returns its path. The lab runs it through its ordinary HF path."""
    import transformers as tf
    from transformers import AutoTokenizer

    from ._util import MOCK_TOKENIZER

    if not (d / "config.json").exists():
        tok = AutoTokenizer.from_pretrained(MOCK_TOKENIZER)
        torch.manual_seed(0)
        kw = dict(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
                  pad_token_id=tok.pad_token_id)
        gqa = dict(num_key_value_heads=2, max_position_embeddings=4096)
        cfg = {"mistral": lambda: tf.MistralForCausalLM(tf.MistralConfig(head_dim=16, tie_word_embeddings=False, **gqa, **kw)),
               "qwen2": lambda: tf.Qwen2ForCausalLM(tf.Qwen2Config(tie_word_embeddings=False, use_sliding_window=False, **gqa, **kw)),
               "phi3": lambda: tf.Phi3ForCausalLM(tf.Phi3Config(tie_word_embeddings=False, **gqa, **kw)),
               "olmo2": lambda: tf.Olmo2ForCausalLM(tf.Olmo2Config(tie_word_embeddings=False, num_key_value_heads=4,
                                                                    max_position_embeddings=4096, **kw)),
               "gpt2": lambda: tf.GPT2LMHeadModel(tf.GPT2Config(vocab_size=len(tok), n_embd=64, n_layer=4, n_head=4, n_positions=256,
                                                                 pad_token_id=tok.pad_token_id, bos_token_id=tok.pad_token_id,
                                                                 eos_token_id=tok.pad_token_id))}[kind]()
        cfg.save_pretrained(d)
        tok.save_pretrained(d)
    return str(d)


def unavailable(need: str) -> str | None:
    """Why a family cannot be built here (None: it can)."""
    if "fla" in need:
        try:
            import fla  # noqa: F401
        except ImportError:
            return "fla is not installed (laptop); the fla mocks also need CUDA"
        if not torch.cuda.is_available():
            return "fla's Triton kernels need CUDA"
    return None


def engine_for(fam: str, workdir: str, device: str = "cpu"):
    from .engine import Engine

    model, need = FAMILIES[fam]
    if model == "@llama":
        model = build_llama(Path(workdir) / "llama_ckpt")
    elif model.startswith("@tiny:"):
        model = build_tiny(fam, Path(workdir) / f"{fam}_ckpt")
    elif model.startswith("@"):
        model = build_hf(model[1:], Path(workdir) / f"{model[1:]}_ckpt")
    return Engine(model, device=device, dtype="float32", workdir=workdir)


def run_all(e, ops=None, log=None, judge: bool = True) -> dict:
    out = {"model": e.model_name, "family": e.arch.family, "kinds": sorted(set(e.arch.kind)), "device": str(e.device),
           "dtype": e.dtype, "ops": {}}
    S = {}
    try:
        S = setup(e)
        for op in ops or registry(e):
            r = run_one(e, S, op, judge)
            out["ops"][op] = r
            if log:
                log(f"{op:28s} {r['status']:8s} {r.get('secs', 0):6.1f}s {r.get('error', r.get('identity', ''))[:150]}")
    finally:
        if S.get("tmp"):
            shutil.rmtree(S["tmp"], ignore_errors=True)  # exports and the edit_from_model copy of the model
    return out


# ---------------------------------------------------------------------------------------------------- tiny configs
# A tested family can be a committed config instead of code: src/interpctl/tiny_configs/<column>.json holds a shrunken
# transformers config (shrink_config) plus "_source" (the Hub id it came from) and "_about" (one line for the matrix).
# Each file adds the harness column <column>; build_tiny turns it into a random checkpoint (seed 0, mock tokenizer), so no
# test needs the network beyond the mock tokenizer. scripts/gen_support_matrix.py --add COL=HUB_ID writes such a file.
TINY_DIR = Path(__file__).resolve().parent / "tiny_configs"
TINY: dict[str, Path] = {}  # column -> its config file
TINY_META = ("_source", "_about", "_source_model_type")
_BOILERPLATE = ("_name_or_path", "architectures", "chunk_size_feed_forward", "dtype", "torch_dtype", "id2label", "label2id",
                "is_encoder_decoder", "output_attentions", "output_hidden_states", "problem_type", "return_dict",
                "transformers_version", "quantization_config", "auto_map", "_attn_implementation_autoset", "use_cache")
SMALL = {"d": 64, "layers": 4, "heads": 4, "kv_heads": 2, "head_dim": 16, "mlp": 128, "window": 8, "experts": 4, "top_k": 2,
         "moe_mlp": 32, "max_pos": 4096}


def check_tiny_column(col: str) -> None:
    """Raise ValueError unless `col` can name a tiny-config column (lower snake_case, not a built-in family)."""
    if not re.fullmatch(r"[a-z][a-z0-9_]*", col):
        raise ValueError(f"column name {col!r}: use lower snake_case (letters, digits, _), e.g. gemma3 or qwen3_moe")
    if col in FAMILIES and not FAMILIES[col][0].startswith("@tiny:"):
        raise ValueError(f"column {col!r} is already a built-in family ({FAMILIES[col][0]}); pick another name")


def register_tiny(col: str, path) -> None:
    """Add (or replace) the harness column `col` built from the tiny config at `path`."""
    check_tiny_column(col)
    p = Path(path)
    spec = json.loads(p.read_text())
    TINY[col] = p
    FAMILIES[col] = (f"@tiny:{col}", "")
    ABOUT[col] = spec.get("_about") or f"{spec.get('model_type', '?')} (tiny config from {spec.get('_source', '?')})"


def _discover_tiny() -> None:
    """Every <column>.json in tiny_configs/ (plus the directories in $INTERPCTL_TINY_CONFIGS, os.pathsep-separated). Runs at
    import (the server imports this module), so a bad file is skipped with a warning instead of raising."""
    dirs = [TINY_DIR] + [Path(x) for x in os.environ.get("INTERPCTL_TINY_CONFIGS", "").split(os.pathsep) if x]
    for d in dirs:
        for p in sorted(d.glob("*.json")) if d.is_dir() else []:
            try:
                register_tiny(p.stem, p)
            except (ValueError, OSError) as x:  # json.JSONDecodeError is a ValueError
                warnings.warn(f"interpctl: skipped tiny config {p}: {x}", stacklevel=2)


def _keep_mix(types: list, n: int) -> list:
    """The first n layer types, with every type of the source present (the last repeated entries give way)."""
    out = list(types[:n])
    for t in dict.fromkeys(types):
        if t in out:
            continue
        for i in range(len(out) - 1, -1, -1):
            if out.count(out[i]) > 1:
                out[i] = t
                break
    return out


def shrink_config(cfg, tok, source: str | None = None, about: str | None = None) -> dict:
    """A tiny version of a causal-LM config (a transformers config or its config.json dict), as the dict a tiny_configs/
    file holds: d=64, 4 layers, 4 heads (2 KV heads if the source uses GQA), head_dim 16, MLP 128, the mock tokenizer's
    vocabulary and pad / bos / eos ids, layer_types cut to 4 keeping the mix, an active sliding window of 8, MoE with 4
    experts (top-2, expert MLP 32), max_position_embeddings <= 4096, the source's tied-embeddings setting, no
    quantization_config. A multimodal config gives its text config (built as the CausalLM class). Refuses remote code
    (auto_map) and model types this transformers does not know (ValueError)."""
    import copy

    import transformers
    from transformers import AutoConfig

    raw = cfg if isinstance(cfg, dict) else cfg.to_dict()
    if raw.get("auto_map"):
        raise ValueError(f"{source or 'this config'} needs remote code (auto_map: {sorted(raw['auto_map'])}); the lab builds tiny "
                         "models only from classes transformers ships, and serving remote-code models is untested")
    if isinstance(cfg, dict):
        mt = cfg.get("model_type")
        if not mt:
            raise ValueError(f"{source or 'this config'} has no model_type")
        try:
            cfg = AutoConfig.for_model(mt, **{k: v for k, v in cfg.items() if k not in ("model_type", *_BOILERPLATE)})
        except (ValueError, KeyError) as x:
            raise ValueError(f"transformers {transformers.__version__} does not know model_type {mt!r} ({x})") from None
    multimodal = cfg.get_text_config(decoder=True) is not cfg
    c = copy.deepcopy(cfg.get_text_config(decoder=True))
    tie = raw.get("tie_word_embeddings", c.tie_word_embeddings) if multimodal else c.tie_word_embeddings
    keys = set(c.to_dict())
    H0, KV0, hd0 = c.num_attention_heads, getattr(c, "num_key_value_heads", None), getattr(c, "head_dim", None)
    c.hidden_size, c.num_hidden_layers, c.num_attention_heads = SMALL["d"], SMALL["layers"], SMALL["heads"]
    if "num_key_value_heads" in keys and KV0 is not None:
        c.num_key_value_heads = SMALL["kv_heads"] if KV0 < H0 else SMALL["heads"]
    if "head_dim" in keys:
        c.head_dim = SMALL["head_dim"]
    if getattr(c, "query_pre_attn_scalar", None) is not None and hd0 is not None and c.query_pre_attn_scalar == hd0:
        c.query_pre_attn_scalar = SMALL["head_dim"]  # Gemma: the score scale is 1/sqrt(head_dim) in the source
    for k in ("intermediate_size", "n_inner"):
        if k in keys and getattr(c, k) is not None:
            setattr(c, k, SMALL["mlp"])
    c.vocab_size = len(tok)
    c.pad_token_id = tok.pad_token_id
    c.eos_token_id = tok.eos_token_id
    c.bos_token_id = tok.bos_token_id if tok.bos_token_id is not None else tok.pad_token_id
    if isinstance(getattr(c, "layer_types", None), list):
        c.layer_types = _keep_mix(c.layer_types, SMALL["layers"])
    if isinstance(getattr(c, "mlp_only_layers", None), list):
        c.mlp_only_layers = [l for l in c.mlp_only_layers if l < SMALL["layers"]]
    if getattr(c, "sliding_window", None) is not None and getattr(c, "use_sliding_window", True) is not False:
        c.sliding_window = SMALL["window"]
    for k in ("num_experts", "num_local_experts", "n_routed_experts"):
        if k in keys and getattr(c, k):
            setattr(c, k, SMALL["experts"])
    if "num_experts_per_tok" in keys and getattr(c, "num_experts_per_tok"):
        c.num_experts_per_tok = SMALL["top_k"]
    for k in ("moe_intermediate_size", "shared_expert_intermediate_size"):
        if k in keys and getattr(c, k):
            setattr(c, k, SMALL["moe_mlp"])
    if "linear_num_key_heads" in keys:  # Qwen3-Next / Qwen3.5 gated DeltaNet layers
        kh, vh = c.linear_num_key_heads, c.linear_num_value_heads
        c.linear_num_key_heads, c.linear_num_value_heads = 2, 2 if vh == kh else 4
        c.linear_key_head_dim = c.linear_value_head_dim = SMALL["head_dim"]
    if "max_position_embeddings" in keys or "n_positions" in keys:
        c.max_position_embeddings = min(int(c.max_position_embeddings), SMALL["max_pos"])
    c.tie_word_embeddings = bool(tie)
    out = {k: v for k, v in c.to_dict().items() if k not in _BOILERPLATE}
    kw = {k: v for k, v in out.items() if k != "model_type"}
    AutoConfig.for_model(out["model_type"], **kw)  # round trip: the shrunken config must validate (layer_types length etc.)
    meta = {"_source": source, "_about": about}
    if cfg.model_type != out["model_type"]:
        meta["_source_model_type"] = cfg.model_type
    return {**{k: v for k, v in meta.items() if v is not None}, **out}


def build_tiny(col: str, d: Path) -> str:
    """A random checkpoint (seed 0) of the tiny config tiny_configs/<col>.json, saved with the mock tokenizer; returns its path."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    from ._util import MOCK_TOKENIZER

    if not (d / "config.json").exists():
        spec = json.loads(TINY[col].read_text())
        kw = {k: v for k, v in spec.items() if k not in TINY_META and k != "model_type"}
        tok = AutoTokenizer.from_pretrained(MOCK_TOKENIZER)
        torch.manual_seed(0)
        AutoModelForCausalLM.from_config(AutoConfig.for_model(spec["model_type"], **kw)).save_pretrained(d)
        tok.save_pretrained(d)
    return str(d)


# ---------------------------------------------------------------------------------------------------- check (serve --check)
# The harness on the loaded model, for a user who wants to know which ops to trust on it. It needs a fresh session: the
# cases add contexts p / q / cl_a ..., datasets, directions and edit sessions under fixed names. check() refuses a used
# session, runs in a scratch workdir, and empties the session again in a finally block.
QUICK_SKIP = ("composition", "edit_from_model", "diff_run", "edit_export_lora", "mlp_cov", "null_test")  # slow, or load a second model copy
HEAD_OPS = ("composition", "das", "head_qk", "head_sources", "qk_attrib")  # the ops behind arch flag head_math
# per-session state the ops create lazily in Engine.__dict__ (stashed before a check, dropped after it)
_LAZY = ("_datasets", "_metrics", "_claim_st", "_lenses", "_delta_store_d", "_covs", "_gate_base", "_ids_sha_memo", "_nf_cache",
         "_claim_reader", "_op_now", "_edit_session")


def used(e) -> list[str]:
    """What this session holds that the harness would overwrite or depend on; empty for a fresh session."""
    d, out = e.__dict__, []
    for what, names in (("contexts", e.ctx), ("directions", e.dirs), ("datasets", d.get("_datasets") or {}),
                        ("claims", (d.get("_claim_st") or {}).get("claims") or {})):
        if names:
            out.append(f"{what} {sorted(names)[:6]}" + (" ..." if len(names) > 6 else ""))
    if d.get("_edit_session") is not None:
        out.append(f"edit session {d['_edit_session']['name']!r}")
    if e.orig_weights:
        out.append(f"weights_edit edits on {sorted(e.orig_weights)[:3]}")
    return out


class _Sandbox:
    """Run the harness on a fresh session and leave it fresh: scratch workdir and journal, `allow_trace` saved, lazily
    created state stashed and dropped, contexts / directions / caches cleared, edits rolled back."""

    def __init__(self, e, what: str):
        from .engine import LabError

        self.e = e
        why = used(e)
        if why:
            raise LabError(f"{what} needs a fresh session, and this one holds {'; '.join(why)}. The harness adds contexts, datasets, "
                           f"directions and edits under fixed names, so it would overwrite yours. Start the server with "
                           f"`serve --check` (the report is cached), or restart it and run `interpctl check` first")

    def __enter__(self):
        e = self.e
        self.stash = {k: e.__dict__.pop(k) for k in _LAZY if k in e.__dict__}
        self.saved = (e.workdir, e.journal_path, e.allow_trace)
        self.tmp = Path(tempfile.mkdtemp(prefix="interpctl_check_"))
        (self.tmp / "arrays").mkdir()
        e.workdir, e.journal_path = self.tmp, self.tmp / "journal.jsonl"
        e.cache.clear()
        return self

    def __exit__(self, *exc):
        e = self.e
        try:
            cleanup(e)  # an edit session or legacy weight edit left open: roll it back (raises if it cannot)
        finally:
            e.ctx.clear()
            e.dirs.clear()
            e.cache.clear()
            for k in _LAZY:
                e.__dict__.pop(k, None)
            e.__dict__.update(self.stash)
            e.workdir, e.journal_path, e.allow_trace = self.saved
            shutil.rmtree(self.tmp, ignore_errors=True)
        return False


def _alternative(msg: str) -> str | None:
    """The alternative a refusal names ('... Use X.' / '...; use X instead'), else None."""
    m = list(re.finditer(r"(?:^|[.;:]\s+)(?:[Uu]se|[Tt]ry) ", msg))
    if not m:
        return None
    alt = msg[m[-1].end():].strip().rstrip(".").strip()
    return re.sub(r"\s+instead$", "", alt) or None


def _env() -> dict:
    import transformers

    out = {"torch": torch.__version__, "transformers": transformers.__version__,
           "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None}
    try:
        import fla

        out["fla"] = fla.__version__
    except ImportError:
        pass
    return out


def _journal(e, entry: dict) -> None:
    with open(e.journal_path, "a") as f:
        f.write(json.dumps({"t": time.strftime("%H:%M:%S"), **entry}) + "\n")


def check(e, mode: str = "quick", judge: bool | None = None, ops: list | None = None, head_math: str | None = None,
          log=None) -> dict:
    """Run the support harness on the loaded model and group the ops by how far to trust them (see summarize for the text
    view). mode quick skips QUICK_SKIP (slow or a second model copy); full runs every op. `trace` runs only when the server
    allows it. judge=None judges identities only in float32 (bf16 / fp16 noise exceeds their tolerances). ops= limits the
    run (tests). head_math="probe": the head-internal probe instead (probe_head_math). Needs a fresh session; leaves one."""
    from .engine import LabError

    if head_math is not None:
        if head_math != "probe":
            raise LabError(f"head_math={head_math!r}: the only value is 'probe'")
        return probe_head_math(e, log=log)
    if mode not in ("quick", "full"):
        raise LabError(f"mode={mode!r}: use 'quick' (default) or 'full'")
    judge = e.dtype == "float32" if judge is None else bool(judge)
    every = registry(e)
    unknown = sorted(set(ops or []) - set(every))
    if unknown:
        raise LabError(f"unknown ops {unknown}")
    skip = {op: "not checked (full=true)" for op in QUICK_SKIP if mode == "quick"}
    if not e.allow_trace:
        skip["trace"] = "not checked (the server runs without --allow-trace)"
    if ops:
        skip.update({op: "not requested" for op in every if op not in ops and op not in skip})
    todo = [op for op in every if op not in skip]
    t0 = time.time()
    recs = {}
    with _Sandbox(e, "check"):
        S = {}
        try:
            S = setup(e)
            for op in todo:
                recs[op] = r = run_one(e, S, op, judge)
                if log:
                    log(f"{op:28s} {r['status']:8s} {r.get('secs', 0):6.1f}s {r.get('error', r.get('identity', ''))[:150]}")
        finally:
            if S.get("tmp"):
                shutil.rmtree(S["tmp"], ignore_errors=True)
    rep = {"model": e.model_name, "model_type": getattr(e.hf.config, "model_type", None), "family": e.arch.family,
           "kinds": sorted(set(e.arch.kind)), "dtype": e.dtype, "device": str(e.device), "mode": mode,
           "secs": round(time.time() - t0, 1), "identities_judged": judge}
    if not judge:
        rep["note"] = (f"the model runs in {e.dtype}, so the ops ran but no identity was judged (the identities hold to ~1e-4 "
                       "in float32 only); 'trusted' is empty. Restart with --dtype float32 to judge them")
    rep.update(_group(recs))
    rep["not_checked"] = skip
    rep["env"] = _env()
    rep["detail"] = recs
    _journal(e, {"op": "check", "args": {"mode": mode}, "secs": rep["secs"],
                 "result": {k: len(rep[k]) for k in ("trusted", "unverified", "refused", "failed", "not_checked")}})
    return rep


def _group(recs: dict) -> dict:
    out = {"trusted": sorted(op for op, r in recs.items() if r["status"] == "ok"),
           "unverified": sorted(op for op, r in recs.items() if r["status"] == "ran"), "refused": {}, "failed": {}}
    for op, r in sorted(recs.items()):
        if r["status"] == "refused":
            out["refused"][op] = {"reason": r.get("error", ""), "alternative": _alternative(r.get("error", ""))}
        elif r["status"] not in ("ok", "ran"):
            why = r.get("error") or "; ".join(r.get("leak", [])) or r.get("identity", "")
            out["failed"][op] = {"status": r["status"], "error": why}
    return out


def probe_head_math(e, log=None) -> dict:
    """Diagnostic for a softmax model whose type the head-internal ops (HEAD_OPS) do not list: switch arch flag head_math on
    for the duration, run the five cases with their identity checks against the model's own eager attention, switch it
    back. Never enables anything. Needs float32 and a fresh session."""
    from .engine import LabError

    f = e.arch.flags
    mt = getattr(e.hf.config, "model_type", None)
    out = {"probe": "head_math", "model": e.model_name, "model_type": mt, "family": e.arch.family, "enabled_now": bool(f.head_math)}
    fits = {"hf_softmax": e.arch.family == "hf_softmax", "separate_qkv": bool(f.separate_qkv), "hf_attention": bool(f.hf_attention)}
    out["structure"] = fits
    if not all(fits.values()):
        out.update(applies=False, passed=None, reason="the head-internal ops need HF softmax attention with separate q / k / v / o "
                   f"projections and the HF attention interface; this model lacks {[k for k, v in fits.items() if not v]}. "
                   "Nothing to probe", next_steps=[])
        return out
    if e.dtype != "float32":
        raise LabError(f"head_math=probe judges identities at ~1e-5 and needs float32; the model runs in {e.dtype} (restart with --dtype float32)")
    recs = {}
    with _Sandbox(e, "head_math=probe"):
        S, was = {}, f.head_math
        try:
            S = setup(e)
            f.head_math = True
            for op in HEAD_OPS:
                recs[op] = r = run_one(e, S, op, True)
                if log:
                    log(f"{op:28s} {r['status']:8s} {r.get('error', r.get('identity', ''))[:150]}")
        finally:
            f.head_math = was
            if S.get("tmp"):
                shutil.rmtree(S["tmp"], ignore_errors=True)
    passed = all(r["status"] == "ok" for r in recs.values())
    qk_norm = any(hasattr(e._mix(l), "q_norm") for l in range(e.L) if e.arch.kind[l] == "softmax")
    out.update(applies=True, passed=passed, results={op: {k: r[k] for k in ("status", "identity", "error") if k in r} for op, r in recs.items()})
    if f.head_math:
        out["next_steps"] = ["head_math is already on for this model; the support harness checks these ops on every run"]
    elif passed:
        steps = [f"In src/interpctl/arch.py, add {mt!r} to HEAD_MATH_TYPES."]
        if qk_norm:
            steps[0] += (" The model has per-head q/k norms, and HEAD_MATH_TYPES today admits only layouts without them: "
                         "_head_math needs the relaxation for listed types with per-head q/k norms first (docs/adding_a_model.md)")
        steps += [f"Add a tested column: python scripts/gen_support_matrix.py --add {mt}=<hub id>",
                  "Add the family to the parametrized cases of tests/test_lab_headmath.py",
                  "Regenerate the matrix; the five ops should move from grd to ok in the new column",
                  "Open a PR with the probe output"]
        out["next_steps"] = steps
    else:
        bad = sorted(op for op, r in recs.items() if r["status"] != "ok")
        out["next_steps"] = [f"Do not enable head_math for {mt!r}: {bad} did not reproduce the model's own attention.",
                             "Compare the failing identity with the model's attention code (headmath.py reads q/k norms, score "
                             "scale, softcap, sliding window and sandwich norms); a layout it does not model needs code there first"]
    _journal(e, {"op": "check", "args": {"head_math": "probe"}, "result": {"passed": passed}})
    return out


# ---------------------------------------------------------------------------------------------------- report views
_TITLES = (("trusted", "Trusted", "ran, and its identity check held"),
           ("unverified", "Unverified", "returned without error; nothing checked the numbers"),
           ("refused", "Refused", "declined to run on this model, with a reason"),
           ("failed", "Failed", "crashed, failed its identity check, or left state behind"),
           ("not_checked", "Not checked", "skipped in this run"))


def summarize(rep: dict, width: int = 100) -> str:
    """The human-readable view of a check() report (`interpctl check --text`)."""
    import textwrap

    if rep.get("probe") == "head_math":
        lines = [f"head_math probe: {rep['model']} ({rep['model_type']}, family {rep['family']})"]
        if not rep.get("applies"):
            return "\n".join(lines + [f"Does not apply: {rep['reason']}"])
        lines.append("Passed: every head-internal op reproduced the model's attention" if rep["passed"]
                     else "Failed: at least one head-internal op did not reproduce the model's attention")
        for op, r in rep["results"].items():
            lines.append(f"  {op:14s} {r['status']:8s} {(r.get('identity') or r.get('error') or '')[:width - 26]}")
        lines += ["", "Next steps:"] + [f"  {i}. {s}" for i, s in enumerate(rep["next_steps"], 1)]
        return "\n".join(lines)
    head = (f"interpctl check: {rep['model']} (model_type {rep['model_type']}, family {rep['family']}), {rep['dtype']} on "
            f"{rep['device']}, {rep['mode']} mode, {rep['secs']} s")
    lines = [head]
    if not rep["identities_judged"]:
        lines.append("Identities not judged: " + rep.get("note", ""))
    for key, title, what in _TITLES:
        grp = rep[key]
        lines += ["", f"{title} ({len(grp)}): {what}"]
        if not grp:
            lines.append("  none")
        elif isinstance(grp, list):
            lines += textwrap.wrap(", ".join(grp), width, initial_indent="  ", subsequent_indent="  ")
        elif key == "refused":
            for op, r in grp.items():
                lines.append(f"  {op}: " + (f"use {r['alternative']}" if r["alternative"] else r["reason"][:width - len(op) - 4]))
        elif key == "failed":
            for op, r in grp.items():
                lines.append(f"  {op} ({r['status']}): {r['error'][:width - len(op) - 16]}")
        else:
            by = {}
            for op, why in grp.items():
                by.setdefault(why, []).append(op)
            for why, names in by.items():
                lines += textwrap.wrap(", ".join(names) + f": {why}", width, initial_indent="  ", subsequent_indent="    ")
    return "\n".join(lines)


def run_stamp(secs: float, env: dict | None = None) -> dict:
    """Where and when a real_<model>.json run happened (scripts/support_real.py and real_record): Slurm job, seconds, GPU,
    torch, timestamp, and the fla version when fla is installed."""
    env = _env() if env is None else env
    out = {"job": os.environ.get("SLURM_JOB_ID"), "secs": secs, "gpu": env.get("gpu"), "torch": env.get("torch"),
           "when": time.strftime("%Y-%m-%dT%H:%M:%S")}
    if "fla" in env:
        out["fla"] = env["fla"]
    return out


def real_record(rep: dict) -> dict:
    """A check() report in the format of scripts/support_real.py's real_<model>.json (a real-checkpoint column), plus
    check_mode and identities_judged."""
    rec = {k: rep[k] for k in ("model", "family", "kinds", "device", "dtype")}
    rec["ops"] = rep["detail"]
    rec.update(run_stamp(rep["secs"], rep["env"]))
    rec.update(check_mode=rep["mode"], identities_judged=rep["identities_judged"])
    return rec


def real_tag(model: str) -> str:
    """The file stem scripts/support_real.py gives a model: real_<tag>.json."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model)


def _complete(rec: dict) -> bool:
    """A real_<model>.json that covers every op: a full-mode (support_real.py runs are full) float32 run."""
    return bool(rec.get("ops")) and rec.get("dtype") == "float32" and rec.get("check_mode", "full") == "full"


def save_real(rep: dict, path, force: bool = False) -> Path:
    """Write real_record(rep) to `path`. Refuses (ValueError) to replace a complete column (a full float32 run) with a
    quick-mode or non-float32 one unless force."""
    path, rec = Path(path), real_record(rep)
    if not force and not _complete(rec) and path.exists():
        try:
            old = json.loads(path.read_text())
        except (OSError, ValueError):
            old = {}
        if _complete(old):
            why = [f"{rec['check_mode']} mode (skips {', '.join(QUICK_SKIP)})"] if rec["check_mode"] != "full" else []
            why += [f"{rec['dtype']} (identities are judged only in float32)"] if rec["dtype"] != "float32" else []
            raise ValueError(f"{path} holds a full float32 run, and this report is {' and '.join(why)}: saving it would "
                             f"replace a complete support-matrix column with a partial one. Run `interpctl check full=true` "
                             f"on a float32 server, save elsewhere, or pass force=true to overwrite")
    path.write_text(json.dumps(rec, indent=1) + "\n")
    return path


_discover_tiny()
