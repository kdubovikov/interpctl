"""Time one exact head-patching sweep (every head, patched one at a time at the last position, src -> dst, logit-diff metric)
on a small random-weight Qwen3 on the CPU, three ways, and check that they agree:

  interpctl   Engine.call("head_sweep") in-process (no HTTP), with its default prefix reuse (the clean prefix's keys / values
              are computed once and only the patched last position is re-run per head) and with prefix reuse off
  hooks       a minimal hand-written PyTorch baseline: forward pre-hook on o_proj, full forward per head (logits of the
              last position only), batched 16 rows and unbatched
  nnsight     one nnsight trace per head (the straightforward nnsight idiom), if nnsight is installed

    python scripts/bench/patch_sweep_bench.py [--layers 8] [--d 512] [--heads 8] [--tokens 128] [--repeats 3] [--out x.json]

The model is random (no pretrained weights are downloaded; only the Qwen3 tokenizer files). Numbers are wall-clock on
whatever machine runs this; they compare implementations of the same sweep, not libraries in general.
"""

from __future__ import annotations

import argparse
import json
import platform
import tempfile
import time
from pathlib import Path

import torch

TEXT = ("The box on the table holds a small key, an apple and a folded note. The note says that the key opens the red door "
        "at the end of the hall, and that the apple is for the guard. Question: is the apple red? Answer:")


def build_model(d, layers, heads, out_dir):
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

    from interpctl._util import MOCK_TOKENIZER

    tok = AutoTokenizer.from_pretrained(MOCK_TOKENIZER)
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=len(tok), hidden_size=d, intermediate_size=4 * d, num_hidden_layers=layers,
                      num_attention_heads=heads, num_key_value_heads=max(1, heads // 2), head_dim=d // heads,
                      max_position_embeddings=4096, attn_implementation="sdpa", pad_token_id=tok.pad_token_id)
    m = Qwen3ForCausalLM(cfg).eval()
    m.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    return out_dir


def ids_pair(tok, n_tokens):
    ids = tok(TEXT, add_special_tokens=False).input_ids
    while len(ids) < n_tokens:
        ids = ids + ids
    ids = ids[-n_tokens:]
    q = list(ids)
    q[-8] = tok(" green", add_special_tokens=False).input_ids[0]  # dst differs from src at one token near the end
    return ids, q


def timeit(fn, repeats):
    fn()  # warm-up
    ts = []
    for _ in range(repeats):
        t = time.perf_counter()
        out = fn()
        ts.append(time.perf_counter() - t)
    return min(ts), sorted(ts)[len(ts) // 2], out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--threads", type=int, default=0, help="torch threads (0 = torch default)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    from interpctl.engine import Engine

    tmp = Path(tempfile.mkdtemp(prefix="interpctl_bench_"))
    path = build_model(a.d, a.layers, a.heads, str(tmp / "model"))
    eng = Engine(path, device="cpu", dtype="float32", workdir=str(tmp / "run"))
    tok, hf = eng.tok, eng.hf
    src, dst = ids_pair(tok, a.tokens)
    ya, yb = tok(" yes", add_special_tokens=False).input_ids[0], tok(" no", add_special_tokens=False).input_ids[0]
    metric = {"suffix": "", "a": " yes", "b": " no"}
    eng.call("ctx_add", {"name": "src", "ids": src, "metric": metric})
    eng.call("ctx_add", {"name": "dst", "ids": dst, "metric": metric})
    L, H, hd, T = eng.L, eng.H, eng.hd, len(src)
    units = [(l, h) for l in range(L) for h in range(H)]

    def lab_sweep(reuse):
        eng.prefix_reuse = reuse
        eng.cache.clear()  # no cached src activations between repeats: every repeat pays for the src capture
        r = eng.call("head_sweep", {"src": "src", "dst": "dst", "pos": "decision", "heads": [list(u) for u in units],
                                    "precision": "full"})
        m_dst, m_src = r["m_dst"], r["m_src"]
        return {(l, h): m_dst + rec * (m_src - m_dst) for l, h, rec in r["per_head"]}

    # ---- minimal hook baseline
    oprojs = [eng.layers[l].self_attn.o_proj for l in range(L)]

    def ld(logits):
        lp = torch.log_softmax(logits.float(), -1)
        return (lp[..., ya] - lp[..., yb])

    @torch.inference_mode()
    def hook_sweep(batch=16):
        cap = {}
        hs = [o.register_forward_pre_hook(lambda m, args, l=l: cap.__setitem__(l, args[0][0, -1].clone())) for l, o in enumerate(oprojs)]
        hf(torch.tensor([src]))
        for h_ in hs:
            h_.remove()
        out = {}
        x = torch.tensor([dst])
        for i in range(0, len(units), batch):
            chunk = units[i:i + batch]

            def pre(m, args, l):
                if all(ul != l for ul, _ in chunk):
                    return None
                y = args[0].clone()
                for r, (ul, uh) in enumerate(chunk):
                    if ul == l:
                        y[r, -1, uh * hd:(uh + 1) * hd] = cap[l][uh * hd:(uh + 1) * hd]
                return (y,)
            hs = [o.register_forward_pre_hook(lambda m, args, l=l: pre(m, args, l)) for l, o in enumerate(oprojs)]
            logits = hf(x.expand(len(chunk), T), logits_to_keep=1).logits[:, -1]
            for h_ in hs:
                h_.remove()
            for (u, v) in zip(chunk, ld(logits).tolist()):
                out[u] = v
        return out

    res = {"machine": {"platform": platform.platform(), "processor": platform.processor() or platform.machine(),
                       "torch": torch.__version__, "threads": torch.get_num_threads()},
           "model": {"layers": L, "d": a.d, "heads": H, "head_dim": hd, "tokens": T, "vocab": len(tok), "dtype": "float32",
                     "weights": "random (seed 0)"},
           "sweep": f"{len(units)} heads, one at a time, last position", "repeats": a.repeats, "timings_s": {}}
    ref = None
    for name, fn in (("interpctl_head_sweep_prefix_reuse", lambda: lab_sweep(True)),
                     ("interpctl_head_sweep_no_reuse", lambda: lab_sweep(False)),
                     ("hooks_batched16_full_forward", hook_sweep),
                     ("hooks_unbatched_full_forward", lambda: hook_sweep(batch=1))):
        best, med, out = timeit(fn, a.repeats)
        ref = ref or out
        res["timings_s"][name] = {"min": round(best, 4), "median": round(med, 4),
                                  "max_abs_diff_vs_first": max(abs(out[u] - ref[u]) for u in units)}
        print(name, res["timings_s"][name], flush=True)
    try:
        import nnsight

        cls = getattr(nnsight, "TransformersModel", None) or nnsight.LanguageModel
        nm = cls(hf, tokenizer=tok)

        @torch.inference_mode()
        def nn_sweep():
            xs, xd = torch.tensor([src]), torch.tensor([dst])
            caps = []
            with nm.trace(xs):
                for l in range(L):
                    caps.append(nm.model.layers[l].self_attn.o_proj.input[0, -1].save())
            caps = [c.value if hasattr(c, "value") else c for c in caps]
            out = {}
            for l, h in units:
                with nm.trace(xd):
                    inp = nm.model.layers[l].self_attn.o_proj.input
                    inp[0, -1, h * hd:(h + 1) * hd] = caps[l][h * hd:(h + 1) * hd]
                    lg = nm.lm_head.output[0, -1].save()
                lg = lg.value if hasattr(lg, "value") else lg
                out[(l, h)] = float(ld(lg))
            return out
        best, med, out = timeit(nn_sweep, a.repeats)
        res["timings_s"]["nnsight_one_trace_per_head"] = {"min": round(best, 4), "median": round(med, 4),
                                                          "max_abs_diff_vs_first": max(abs(out[u] - ref[u]) for u in units),
                                                          "nnsight": nnsight.__version__}
        print("nnsight_one_trace_per_head", res["timings_s"]["nnsight_one_trace_per_head"], flush=True)
    except ImportError:
        res["timings_s"]["nnsight_one_trace_per_head"] = "nnsight not installed"
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
