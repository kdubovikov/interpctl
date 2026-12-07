#!/usr/bin/env python
"""Time one exact head sweep four ways on one GPU, and check that the four agree.

The job: patch every attention head (every layer x head) from a clean context into a corrupt one at the decision (last) position,
one head at a time, and read the logit difference of two answer tokens at that position; recovery = (patched - corrupt) /
(clean - corrupt). Same pair of contexts, fp32, no TF32, for every implementation:

  interpctl  `Engine.call("head_sweep")` from this checkout, in-process (the page's tool)
  naive      plain nnsight, one trace per head, the whole prompt re-run each time (what a first-time user writes)
  batched    plain nnsight, 64 heads per trace as a batch of identical prompts, the whole prompt re-run
  prefix     plain nnsight with hand-written prefix-KV reuse: the shared prefix runs once with use_cache=True, then one
             trace of the last token per batch of 64 heads on a copy of the cache (every performance feature a user can reach)

Each implementation measures everything from token ids to the [layers, heads] recovery array: the clean forwards it needs
(and, for interpctl, its own activation cache is cleared before every run so the source forward is included).
The baselines run under torch.inference_mode (as the engine does), with logits_to_keep=1 (only the decision position goes
through the LM head, as in the engine); nnsight 0.8's TransformersModel, sdpa attention, fp32.

  python scripts/bench_head_sweep_a100.py all     --out docs/bench/head_sweep_a100 [--models Qwen/Qwen3-1.7B Qwen/Qwen3-8B]
  python scripts/bench_head_sweep_a100.py run     MODEL IMPL --out DIR      # one (model, implementation) in this process
  python scripts/bench_head_sweep_a100.py combine --out DIR                 # raw/*.json -> results.json

`all` runs every (model, implementation) in its own process (one model in GPU memory at a time) and then combines.
Needs interpctl importable (PYTHONPATH=<checkout>/src), torch, transformers, nnsight; HF_HOME / HF_HUB_OFFLINE for the weights.
"""
from __future__ import annotations

import argparse
import copy
import datetime
import glob
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np

IMPLS = {
    "interpctl": "interpctl head_sweep (Engine, in-process)",
    "naive": "plain nnsight: one trace per head, full prompt each time",
    "batched": "plain nnsight: 64 heads per trace, full prompt each time",
    "prefix": "plain nnsight + hand-written prefix-KV reuse: suffix only, 64 heads per trace",
}
CHUNK = 64  # heads per trace for batched / prefix (interpctl's own largest batch with prefix reuse)
SLOW_S = 600.0  # a warm-up run longer than this: one timed run only
MODELS = ["Qwen/Qwen3-1.7B", "Qwen/Qwen3-8B"]


def contexts():
    """The two pairs of contexts: (src = clean, dst = corrupt, answer tokens a / b)."""
    body = " ".join(f"Line {i}: the {w} box holds item {i} and a small key." for i, w in enumerate(["red", "blue", "green", "old", "new"] * 4))
    return {
        # scripts/site_cases.sh, case 1 (the page's worked example)
        "case1": {"label": "case 1: Eiffel Tower -> Colosseum, ' Paris' vs ' Rome' (short prompt)",
                  "src": "Fact: the Eiffel Tower is located in the city of", "dst": "Fact: the Colosseum is located in the city of",
                  "a": " Paris", "b": " Rome"},
        # two long contexts that differ in one early word
        "long357": {"label": "long prompt: 'red' vs 'black' lamp, ' yes' vs ' no' (the earlier bench's contexts)",
                    "src": f"The red lamp is on the table. {body} Question: is the lamp red? Answer:",
                    "dst": f"The black lamp is on the table. {body} Question: is the lamp red? Answer:", "a": " yes", "b": " no"},
    }


def sync():
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elif torch.backends.mps.is_available():
        torch.mps.synchronize()


def device_of(arg):
    import torch

    return arg or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


# ------------------------------------------------------------------------------------------------ plain nnsight baselines
def load_nnsight(name, device):
    from nnsight import TransformersModel

    m = TransformersModel(name, task="text-generation", dtype="float32", attn_implementation="sdpa", device_map=device)
    m.dispatch()
    return m


class Plain:
    """The plain-nnsight view of a model: envoys by HF path, the head geometry, the answer tokens."""

    def __init__(self, model):
        cfg = model.config
        self.m, self.L, self.H, self.hd = model, cfg.num_hidden_layers, cfg.num_attention_heads, getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
        self.tok = model.tokenizer

    def oproj(self, l):
        return self.m.model.layers[l].self_attn.o_proj

    def ids(self, text, rows=1):
        import torch

        return torch.tensor([self.tok(text, add_special_tokens=False).input_ids] * rows)

    def clean(self, ids, a, b, grab_heads):
        """One clean trace: the logit difference at the last token (and every layer's o_proj input at the last token)."""
        m = self.m
        acts = []
        with m.trace(ids, logits_to_keep=1):
            for l in range(self.L if grab_heads else 0):
                acts.append(self.oproj(l).input[0, -1].clone().save())
            lg = m.lm_head.output[0, -1]
            v = (lg[a] - lg[b]).save()
        return float(v), acts

    def patch_rows(self, rows, src_acts):
        """Inside a trace whose batch rows are the sweep units `rows` = [(layer, head) | None]: write the clean head output into
        each row at the decision position (layers in forward order). Row i of the batch is rows[i]."""
        by_layer = {}
        for i, u in enumerate(rows):
            if u is not None:
                by_layer.setdefault(u[0], []).append((i, u[1]))
        hd = self.hd
        for l in sorted(by_layer):
            z = self.oproj(l).input
            for i, h in by_layer[l]:
                z[i, -1, h * hd:(h + 1) * hd] = src_acts[l][h * hd:(h + 1) * hd]


def sweep_naive(P, src_ids, dst_ids, a, b):
    import torch

    m_src, acts = P.clean(src_ids, a, b, True)
    m_dst, _ = P.clean(dst_ids, a, b, False)
    vals, hd = [], P.hd
    for l in range(P.L):
        for h in range(P.H):
            with P.m.trace(dst_ids, logits_to_keep=1):
                P.oproj(l).input[0, -1, h * hd:(h + 1) * hd] = acts[l][h * hd:(h + 1) * hd]
                lg = P.m.lm_head.output[0, -1]
                vals.append((lg[a] - lg[b]).save())
    return m_src, m_dst, torch.stack(vals).cpu().double().numpy().reshape(P.L, P.H)


def sweep_batched(P, src_ids, dst_ids, a, b):
    import torch

    m_src, acts = P.clean(src_ids, a, b, True)
    m_dst, _ = P.clean(dst_ids, a, b, False)
    units = [(l, h) for l in range(P.L) for h in range(P.H)]
    out = []
    for k in range(0, len(units), CHUNK):
        rows = units[k:k + CHUNK]
        with P.m.trace(dst_ids.repeat(len(rows), 1), logits_to_keep=1):
            P.patch_rows(rows, acts)
            lg = P.m.lm_head.output[:, -1]
            out.append((lg[:, a] - lg[:, b]).save())
    return m_src, m_dst, torch.cat(out).cpu().double().numpy().reshape(P.L, P.H)


def sweep_prefix(P, src_ids, dst_ids, a, b):
    """Prefix KV reuse by hand: the corrupt prompt's first T-1 tokens run once with use_cache=True; every batch of heads is one
    trace of the last token on a copy of that cache repeated over the batch. The clean-corrupt value is one more row (no patch)."""
    import torch

    m_src, acts = P.clean(src_ids, a, b, True)
    with P.m.trace(dst_ids[:, :-1], use_cache=True, logits_to_keep=1):
        kv = P.m.output.past_key_values.save()
    last = dst_ids[:, -1:]
    units = [None] + [(l, h) for l in range(P.L) for h in range(P.H)]
    out = []
    for k in range(0, len(units), CHUNK):
        rows = units[k:k + CHUNK]
        cache = copy.deepcopy(kv)
        cache.batch_repeat_interleave(len(rows))
        with P.m.trace(last.repeat(len(rows), 1), past_key_values=cache, use_cache=True, logits_to_keep=1):
            P.patch_rows(rows, acts)
            lg = P.m.lm_head.output[:, -1]
            out.append((lg[:, a] - lg[:, b]).save())
    v = torch.cat(out).cpu().double().numpy()
    return m_src, float(v[0]), v[1:].reshape(P.L, P.H)


# ------------------------------------------------------------------------------------------------ one (model, implementation)
def run_one(args):
    import torch

    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    dev = device_of(args.device)
    t_load = time.perf_counter()
    cases = contexts()
    res = {"model": args.model, "impl": args.impl, "label": IMPLS[args.impl], "device": dev, "chunk": CHUNK if args.impl in ("batched", "prefix") else None,
           "cases": {}}
    if args.impl == "interpctl":
        from interpctl.engine import Engine

        eng = Engine(args.model, device=dev, dtype="float32", workdir=tempfile.mkdtemp())
        tok, L, H = eng.tok, eng.L, eng.H
        res["tf32"] = eng.tf32
    else:
        P = Plain(load_nnsight(args.model, dev))
        tok, L, H = P.tok, P.L, P.H
    res["load_s"] = round(time.perf_counter() - t_load, 1)
    res["layers"], res["heads_per_layer"] = L, H
    for cname, c in cases.items():
        if args.cases and cname not in args.cases:
            continue
        enc = lambda s: tok(s, add_special_tokens=False).input_ids  # noqa: E731
        a, b = enc(c["a"]), enc(c["b"])
        assert len(a) == len(b) == 1, "single-token answers only"
        a, b = a[0], b[0]
        if args.impl == "interpctl":
            M = {"suffix": "", "a": c["a"], "b": c["b"]}
            eng.call("ctx_add", {"name": "src", "text": c["src"], "metric": M})
            eng.call("ctx_add", {"name": "dst", "text": c["dst"], "metric": M})
            n_src, n_dst = len(eng._get_ctx("src")["ids"]), len(eng._get_ctx("dst")["ids"])

            def once():
                eng.cache.clear()  # the source forward (activation cache) is part of every run
                r = eng.call("head_sweep", {"src": "src", "dst": "dst", "top": 5, "precision": "full"})
                sync()
                return r["m_src"], r["m_dst"], np.load(r["array"]), r
        else:
            fn = {"naive": sweep_naive, "batched": sweep_batched, "prefix": sweep_prefix}[args.impl]
            src_ids, dst_ids = P.ids(c["src"]).to(dev), P.ids(c["dst"]).to(dev)
            n_src, n_dst = src_ids.shape[1], dst_ids.shape[1]

            def once():
                with torch.inference_mode():
                    m_src, m_dst, vals = fn(P, src_ids, dst_ids, a, b)
                sync()
                return m_src, m_dst, (vals - m_dst) / (m_src - m_dst), None
        t = time.perf_counter()
        m_src, m_dst, rec, extra = once()  # warm-up (also the first look at how slow this implementation is)
        warm = time.perf_counter() - t
        n = 1 if warm > SLOW_S else args.runs
        ts = []
        for _ in range(n):
            t = time.perf_counter()
            m_src, m_dst, rec, extra = once()
            ts.append(time.perf_counter() - t)
        rec = np.asarray(rec, dtype=np.float64)
        ent = {"tokens_src": n_src, "tokens_dst": n_dst, "m_src": float(m_src), "m_dst": float(m_dst), "warmup_s": round(warm, 3),
               "runs_s": [round(x, 4) for x in ts], "n_runs": n, "median_s": round(statistics.median(ts), 4), "min_s": round(min(ts), 4),
               "recovery": rec.tolist()}
        if n < args.runs:
            ent["note"] = f"the warm-up run took {warm:.0f} s (> {SLOW_S:.0f} s), so one timed run only"
        if extra is not None and extra.get("prefix_reuse") is not None:
            ent["prefix_reuse"] = extra["prefix_reuse"]
        res["cases"][cname] = ent
        print(f"[{args.model} {args.impl} {cname}] tokens {n_src}/{n_dst} warm-up {warm:.2f}s runs {ent['runs_s']} median {ent['median_s']}s", flush=True)
    res["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1) if dev == "cuda" else None
    try:
        gpu_uuid = str(torch.cuda.get_device_properties(0).uuid)
    except Exception:
        gpu_uuid = ""
    # host name, scheduler job and GPU serial stay private: only a short hash of them is kept, enough to tell whether two runs shared a GPU
    machine = hashlib.sha256(f"{platform.node()}|{os.environ.get('SLURM_JOB_ID', '')}|{gpu_uuid}".encode()).hexdigest()[:12]
    env = {"device": dev, "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
           "machine": machine, "versions": versions(), "python": platform.python_version()}
    res["env"] = env
    os.makedirs(os.path.join(args.out, "raw"), exist_ok=True)
    path = os.path.join(args.out, "raw", f"{args.model.replace('/', '_')}__{args.impl}.json")
    json.dump(res, open(path, "w"))
    print("wrote", path, flush=True)


# ------------------------------------------------------------------------------------------------ combine
def versions():
    import importlib.metadata as md

    return {k: md.version(k) for k in ("torch", "transformers", "nnsight", "nnterp")}  # (as of the process that calls it)


def combine(args):
    raws = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(args.out, "raw", "*.json")))]
    cases = contexts()
    entries = []
    for model in dict.fromkeys(r["model"] for r in raws):
        for cname, c in cases.items():
            by = {r["impl"]: r for r in raws if r["model"] == model and cname in r["cases"]}
            if "interpctl" not in by:
                continue
            ref = np.array(by["interpctl"]["cases"][cname]["recovery"])
            e0 = by["interpctl"]["cases"][cname]
            impls = []
            for k in IMPLS:
                if k not in by:
                    continue
                e = by[k]["cases"][cname]
                rec = np.array(e["recovery"])
                d = {"key": k, "label": IMPLS[k], "median_s": e["median_s"], "min_s": e["min_s"], "n_runs": e["n_runs"], "runs_s": e["runs_s"],
                     "max_abs_diff_vs_interpctl": float(np.nanmax(np.abs(rec - ref))), "tokens_src": e["tokens_src"], "tokens_dst": e["tokens_dst"]}
                if by[k]["chunk"]:
                    d["heads_per_trace"] = by[k]["chunk"]
                if "note" in e:
                    d["note"] = e["note"]
                if "prefix_reuse" in e:
                    d["prefix_reuse"] = e["prefix_reuse"]
                impls.append(d)
            tops = np.argsort(-np.abs(ref), axis=None)[:3]
            entries.append({"model": model, "context": cname, "context_label": c["label"], "context_tokens": e0["tokens_dst"],
                            "layers": by["interpctl"]["layers"], "heads_per_layer": by["interpctl"]["heads_per_layer"],
                            "heads": int(ref.size), "metric": f"logit({c['a']!r}) - logit({c['b']!r}) at the last token",
                            "m_src": e0["m_src"], "m_dst": e0["m_dst"],
                            "top3_heads_interpctl": [[int(i // ref.shape[1]), int(i % ref.shape[1]), round(float(ref.flat[i]), 4)] for i in tops],
                            "implementations": impls})
    envs = [r["env"] for r in raws]
    env = {"gpu": envs[0]["gpu"], "precision": "fp32 (TF32 off)", **(envs[0].get("versions") or (json.loads(args.versions) if args.versions else versions())),
           "interpctl_commit": args.commit or os.environ.get("INTERPCTL_COMMIT"),
           "date": datetime.date.today().isoformat(), "python": envs[0].get("python", platform.python_version()),
           "same_gpu_all_runs": len({e["machine"] for e in envs}) == 1,
           "protocol": f"one untimed warm-up run, then the median / min of n_runs timed runs (5; 1 if the warm-up took > {SLOW_S:.0f} s); "
                       "each run = every forward from token ids to the [layers, heads] recovery array; interpctl's activation cache cleared before each run"}
    out = {"environment": env, "entries": entries}
    json.dump(out, open(os.path.join(args.out, "results.json"), "w"), indent=1)
    print(f"{'model':16} {'context':8} {'implementation':16} {'median_s':>9} {'min_s':>8} {'n':>2} {'max|diff|':>10}")
    for e in entries:
        for d in e["implementations"]:
            print(f"{e['model']:16} {e['context']:8} {d['key']:16} {d['median_s']:9.3f} {d['min_s']:8.3f} {d['n_runs']:2d} {d['max_abs_diff_vs_interpctl']:10.2e}")


def run_all(args):
    for model in args.models:
        for impl in IMPLS:
            cmd = [sys.executable, os.path.abspath(__file__), "run", model, impl, "--out", args.out, "--runs", str(args.runs)]
            if args.device:
                cmd += ["--device", args.device]
            if args.cases:
                cmd += ["--cases", *args.cases]
            print("+", " ".join(cmd), flush=True)
            r = subprocess.run(cmd)
            if r.returncode:
                print(f"!! {model} {impl} exited with {r.returncode}", flush=True)
    combine(args)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "combine", "all"):
        p = sp.add_parser(name)
        p.add_argument("--out", default="docs/bench/head_sweep_a100")
        p.add_argument("--runs", type=int, default=5)
        p.add_argument("--device")
        p.add_argument("--versions", help="JSON of library versions for results.json when the raw files predate the versions field")
        p.add_argument("--cases", nargs="+", help="only these contexts (default: all)")
        p.add_argument("--commit", help="interpctl commit hash recorded in results.json (default: $INTERPCTL_COMMIT)")
        if name == "run":
            p.add_argument("model")
            p.add_argument("impl", choices=list(IMPLS))
        if name == "all":
            p.add_argument("--models", nargs="+", default=MODELS)
    a = ap.parse_args()
    {"run": run_one, "combine": combine, "all": run_all}[a.cmd](a)
