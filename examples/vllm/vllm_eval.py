#!/usr/bin/env python
"""Evaluate base vs LoRA adapter(s) on a running vLLM OpenAI server with generation-level metrics and paired bootstrap CIs.

Standard library only for `run` (it runs from the vLLM environment, which does not have the project installed); `make-prompts`
imports interpctl and runs from the project venv.

  python examples/vllm/vllm_eval.py make-prompts --out prompts.jsonl [--items task.jsonl] [--n-cap 40]
  python examples/vllm/vllm_eval.py run --url http://HOST:8000 --model <served name> --prompts prompts.jsonl \\
      [--adapter edit=/abs/path/lora_edit] [--adapter control=/abs/path/lora_control] [--no-load] \\
      [--max-tokens 64] [--chat] [--ngram 4] [--repeats 3] [--n-boot 2000] [--seed 0] [--timeout 600] --out result.json

Server (verified against vllm 0.30.0, vllm/entrypoints/serve/lora/api_router.py and vllm/config/lora.py): start with
  VLLM_ALLOW_RUNTIME_LORA_UPDATING=True vllm serve <model> --served-model-name <name> --enable-lora --max-lora-rank <1|8|16|32|64|128|256|320|512>
  --max-loras N --max-cpu-loras N
then POST /v1/load_lora_adapter {"lora_name", "lora_path"} (plain-text 200 reply; 400 if the name is already loaded) and address the adapter
as "model": <lora_name> in /v1/completions or /v1/chat/completions; POST /v1/unload_lora_adapter {"lora_name"} removes it.
Every endpoint string is in ENDPOINTS below.

`push` serves a weight edit by pushing it into the running server's parameters (examples/vllm/vllm_push_ext.py: it explains `captured`, the server
flags and what is pushed) or, when route() says so, as a LoRA adapter:
  python examples/vllm/vllm_eval.py push --url http://HOST:8000 --model <served name> --edit-dir /abs/edit_export_dir [--lora-dir /abs/lora_dir] \\
      [--control-dir /abs/control_edit_dir] [--max-lora-rank 32] [--prefer auto|lora|push] [--max-rel-err 0.05] [--allow-lossy] --prompts prompts.jsonl --out result.json
Exit codes: 3 server unreachable, 4 adapter load failed, 5 push extension missing (VLLM_SERVER_DEV_MODE=1, --worker-extension-cls), 6 refused
(edit not pushable, or its rel_err > --max-rel-err), 7 the server is not back at its base weights (or the prefix cache cannot be reset), 8 --prefer lora
but the edit cannot be served as LoRA."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import string
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ENDPOINTS = {"models": "/v1/models", "load": "/v1/load_lora_adapter", "unload": "/v1/unload_lora_adapter",
             "completions": "/v1/completions", "chat": "/v1/chat/completions",
             "rpc": "/collective_rpc", "reset_cache": "/reset_prefix_cache"}  # rpc and reset_cache exist only with VLLM_SERVER_DEV_MODE=1
LOAD_KEYS = ("lora_name", "lora_path")  # body keys of ENDPOINTS["load"]; unload takes lora_name
RATES = ("loop_rate", "length_hit_rate", "exact_rate", "starts_rate", "mean_tokens")
ITEM_METRIC = {"loop_rate": "loop", "length_hit_rate": "length_hit", "exact_rate": "exact", "starts_rate": "starts", "mean_tokens": "n_tokens"}
RETRY_PAUSE = 2.0
CACHE_PAUSE = 1.0  # between /reset_prefix_cache retries


# ---------------------------------------------------------------------------------------------- HTTP
def _http(method: str, url: str, body: dict | None = None, timeout: float = 600) -> dict:
    """One JSON request without proxies (cluster proxies must not intercept node-local URLs). Returns the parsed JSON body, or
    {"text": raw} for a non-JSON reply (vLLM's load/unload acks are plain text). Raises RuntimeError on HTTP or connection errors."""
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout) as r:
            raw = r.read().decode()
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{method} {url} -> HTTP {e.code}: {e.read().decode(errors='replace')[:500]}") from None
    except (urllib.error.URLError, OSError) as e:
        raise RuntimeError(f"{method} {url} failed: {e}") from None
    try:
        out = json.loads(raw)
        return out if isinstance(out, dict) else {"json": out}
    except ValueError:
        return {"text": raw}


# ---------------------------------------------------------------------------------------------- metrics
def loop_rate(text: str, n: int = 4, repeats: int = 3) -> bool:
    """True when some whitespace-token n-gram (lowercased) of length n occurs at least `repeats` times in the text."""
    w = text.lower().split()
    seen: dict = {}
    for i in range(len(w) - n + 1):
        g = tuple(w[i:i + n])
        seen[g] = seen.get(g, 0) + 1
        if seen[g] >= repeats:
            return True
    return False


def normalize(s: str) -> str:
    """strip, casefold, collapse whitespace, strip trailing punctuation"""
    return " ".join(s.strip().casefold().split()).rstrip(string.punctuation + " ")


def item_metrics(text: str, finish: str | None, n_tokens, answer: str | None, ngram: int, repeats: int) -> dict:
    m = {"loop": loop_rate(text, ngram, repeats), "length_hit": finish == "length", "n_tokens": n_tokens, "exact": None, "starts": None}
    if answer is not None:
        a, t = normalize(answer), normalize(text)
        m["exact"], m["starts"] = t == a, t.startswith(a)
    return m


def _mean(xs):
    xs = [float(x) for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def rates(items: list) -> dict:
    ok = [i for i in items if "error" not in i]
    out = {"n": len(items), "n_error": len(items) - len(ok)}
    for r, k in ITEM_METRIC.items():
        out[r] = _mean(i["metrics"][k] for i in ok)
    return out


def paired_boot(a: dict, b: dict, metric: str, n_boot: int, seed: int) -> dict | None:
    """Paired bootstrap of mean(a) - mean(b) over item ids present (without error, with the metric) in both; percentile 95% CI."""
    ids = [i for i in a if i in b and a[i] is not None and b[i] is not None]
    if not ids:
        return None
    d = [float(a[i]) - float(b[i]) for i in ids]
    n = len(d)
    rng = random.Random(seed)
    means = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo, hi = means[int(0.025 * (n_boot - 1))], means[int(round(0.975 * (n_boot - 1)))]
    return {"delta": sum(d) / n, "ci95": [lo, hi], "n": n}


def _col(items: list, metric: str, group: str | None = None) -> dict:
    return {i["id"]: i["metrics"][ITEM_METRIC[metric]] for i in items if "error" not in i and (group is None or i["group"] == group)}


def compare(conds: dict, pairs: list, n_boot: int, seed: int, min_group: int = 5):
    paired, by_group = {}, {}
    for a, b in pairs:
        key = f"{a}-{b}"
        paired[key] = {m: paired_boot(_col(conds[a], m), _col(conds[b], m), m, n_boot, seed) for m in RATES}
        groups = sorted({i["group"] for i in conds[a]})
        by_group[key] = {}
        for g in groups:
            if sum(1 for i in conds[a] if i["group"] == g and "error" not in i) >= min_group:
                by_group[key][g] = {m: paired_boot(_col(conds[a], m, g), _col(conds[b], m, g), m, n_boot, seed) for m in RATES}
    return paired, by_group


# ---------------------------------------------------------------------------------------------- run
def _request(url: str, model: str, item: dict, args) -> dict:
    """One completion for one item under one condition -> {"text", "finish_reason", "n_tokens", "first_token", "first_logprob"}."""
    chat = "messages" in item or args.chat
    body = {"model": model, "max_tokens": args.max_tokens, "temperature": 0, "seed": args.seed}
    if chat:
        body.update(messages=item.get("messages") or [{"role": "user", "content": item["prompt"]}], logprobs=True, top_logprobs=1)
        if args.chat_kwargs:
            body["chat_template_kwargs"] = json.loads(args.chat_kwargs)
        r = _http("POST", url + ENDPOINTS["chat"], body, args.timeout)
        ch = r["choices"][0]
        text, lp = ch["message"].get("content") or "", ((ch.get("logprobs") or {}).get("content") or [None])[0]
        first, flp = (lp["token"], lp["logprob"]) if lp else (None, None)
    else:
        body.update(prompt=item["prompt"], logprobs=1)
        r = _http("POST", url + ENDPOINTS["completions"], body, args.timeout)
        ch = r["choices"][0]
        text, lp = ch.get("text") or "", ch.get("logprobs") or {}
        first = (lp.get("tokens") or [None])[0]
        flp = (lp.get("token_logprobs") or [None])[0]
    n = (r.get("usage") or {}).get("completion_tokens")
    return {"text": text, "finish_reason": ch.get("finish_reason"), "n_tokens": n, "first_token": first, "first_logprob": flp}


def _one(url, model, item, args) -> dict:
    last = None
    for attempt in range(3):  # first try + 2 retries
        try:
            r = _request(url, model, item, args)
            r["metrics"] = item_metrics(r["text"], r["finish_reason"], r["n_tokens"], item.get("answer"), args.ngram, args.repeats)
            return {"id": item["id"], "group": item.get("group", ""), "kind": item.get("kind", ""), "answer": item.get("answer"), **r}
        except Exception as e:  # request errors are counted, never fatal
            last = f"{type(e).__name__}: {e}"
            if attempt < 2:
                time.sleep(RETRY_PAUSE)
    return {"id": item["id"], "group": item.get("group", ""), "kind": item.get("kind", ""), "error": last}


def _eval(url: str, model: str, items: list, args) -> list:
    """One condition: every item once, sequentially (or args.workers at a time)."""
    if args.workers > 1:
        with ThreadPoolExecutor(args.workers) as ex:
            return list(ex.map(lambda it: _one(url, model, it, args), items))
    return [_one(url, model, it, args) for it in items]


def _report(conds: dict, names: list, args) -> dict:
    """conditions (rates, by_group, items) + paired bootstrap of every name against base (and against control when there is one)."""
    pairs = [(a, "base") for a in names] + [(a, "control") for a in names if "control" in names and a != "control"]
    paired, by_group = compare(conds, pairs, args.n_boot, args.seed)
    return {"conditions": {c: {"rates": rates(v), "by_group": {g: rates([i for i in v if i["group"] == g]) for g in sorted({i["group"] for i in v})},
                               "items": v} for c, v in conds.items()},
            "paired": paired, "paired_by_group": by_group}


def _reachable(url: str, args):
    try:
        _http("GET", url + ENDPOINTS["models"], None, args.timeout)
    except Exception as e:
        print(f"server not reachable: {e}", file=sys.stderr)
        raise SystemExit(3)


def _load_adapter(url: str, name: str, path: str, args) -> None:
    try:
        _http("POST", url + ENDPOINTS["load"], dict(zip(LOAD_KEYS, (name, path))), args.timeout)
    except Exception as e:
        print(f"loading adapter {name} from {path} failed: {e}", file=sys.stderr)
        raise SystemExit(4)


def _unload_adapter(url: str, name: str, args) -> None:
    try:
        _http("POST", url + ENDPOINTS["unload"], {"lora_name": name}, args.timeout)
    except Exception as e:
        print(f"unloading adapter {name} failed: {e}", file=sys.stderr)


def cmd_run(args) -> int:
    t0 = time.time()
    url = args.url.rstrip("/")
    _reachable(url, args)
    items = [json.loads(x) for x in open(args.prompts) if x.strip()]
    adapters = dict(a.split("=", 1) for a in args.adapter)
    loaded = []
    try:
        if not args.no_load:
            for nm, p in adapters.items():
                _load_adapter(url, nm, p, args)
                loaded.append(nm)
        conds = {c: _eval(url, args.model if c == "base" else c, items, args) for c in ["base", *adapters]}
    finally:
        for nm in loaded:
            _unload_adapter(url, nm, args)
    out = {"url": args.url, "model": args.model, "adapters": adapters, "args": vars(args), **_report(conds, list(adapters), args),
           "secs": round(time.time() - t0, 1)}
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    _table(out)
    return 0


def _table(out: dict):
    f = lambda x: "  -  " if x is None else f"{x:6.3f}"
    print(f"{'condition':12s} {'n':>4s} {'err':>4s} " + " ".join(f"{r:>15s}" for r in RATES))
    for c, v in out["conditions"].items():
        r = v["rates"]
        print(f"{c:12s} {r['n']:4d} {r['n_error']:4d} " + " ".join(f"{f(r[k]):>15s}" for k in RATES))
    for k, v in out["paired"].items():
        d = v["loop_rate"]
        if d:
            print(f"  {k}: loop_rate delta {d['delta']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]")


# ---------------------------------------------------------------------------------------------- push
PUSH_HELP = """Serve a weight edit (edit_export directory) on a running vLLM server and evaluate base / edit / control on the same prompts.

route (route(), first match wins; --prefer lora never silently pushes: exit 8 with the reason):
  1. --prefer push                      -> push
  2. no --lora-dir (no LoRA manifest)   -> push
  3. LoRA rank r > --max-lora-rank      -> push
  4. LoRA truncation rel_err > --tol    -> push
  5. otherwise                          -> LoRA (the weights are never touched). On a bf16 server this is the more faithful route for a small
     edit: LoRA keeps dW separate, a push rounds W + dW to bf16.
push: the diffs are added to the server's parameters through a worker extension (examples/vllm/vllm_push_ext.py), the prefix cache is reset,
the edit is evaluated, the base weights are restored bit-exactly (fingerprint and base answers are checked: exit 7 otherwise).
captured = <dW, dW'> / ||dW||^2 where dW' is the change the server dtype actually kept (1 = exact; bf16 swallows entries below half an ulp);
rel_err = ||dW' - dW|| / ||dW||; swallowed = fraction of changed entries that did not move at all. Exit 6 when rel_err > --max-rel-err (unless --allow-lossy);
captured stays near 1 even when the rounding noise dwarfs the edit (rounding is unbiased), so it is a diagnostic, never the gate.
server: VLLM_SERVER_DEV_MODE=1 PYTHONPATH=<repo>/examples/vllm vllm serve <model> --worker-extension-cls vllm_push_ext.LabPushExtension
        [--enable-lora --max-lora-rank N]   (see examples/vllm/README.md)"""


def _rpc(url: str, method: str, spec: dict | None = None, timeout: float = 600) -> list:
    """collective_rpc on every worker (one result per TP rank). The extension methods take one JSON string. A string result or an
    {"error": ...} dict is a worker-side failure -> RuntimeError with its text."""
    r = _http("POST", url + ENDPOINTS["rpc"], {"method": method, "args": [json.dumps(spec or {})], "timeout": timeout}, timeout)
    res = r.get("results")
    if not isinstance(res, list) or not res:
        raise RuntimeError(f"{method}: unexpected reply {str(r)[:300]}")
    for x in res:
        if not isinstance(x, dict):
            raise RuntimeError(f"{method}: worker error: {x}")
        if "error" in x:
            raise RuntimeError(f"{method}: {x['error']}")
    return res


def _reset_cache(url: str, timeout: float) -> None:
    """Drop cached prefix KV (computed under the old weights); fails while requests hold blocks, so retry."""
    for _ in range(5):
        if _http("POST", url + ENDPOINTS["reset_cache"], None, timeout).get("success"):
            return
        time.sleep(CACHE_PAUSE)
    raise RuntimeError("/reset_prefix_cache kept returning success=false (requests in flight from another client?)")


def _fresh_cache(url: str, timeout: float, die) -> None:
    """Cold prefix cache before every condition that is compared with another one: a warm cache changes the prefill numerics (bf16), which flips
    the odd greedy answer and would read as 'the base weights did not come back'."""
    try:
        _reset_cache(url, timeout)
    except RuntimeError as e:
        die(7, str(e))


_SUMS = ("n", "ss_int", "ss_real", "dot", "ss_err", "n_nonzero_int", "n_swallowed")


def _derive(m: dict) -> dict:
    ss = m["ss_int"]
    return {"captured": m["dot"] / ss if ss else 1.0, "rel_err": (m["ss_err"] / ss) ** 0.5 if ss else 0.0,
            "swallowed": m["n_swallowed"] / m["n_nonzero_int"] if m["n_nonzero_int"] else 0.0, "n": m["n"]}


def aggregate(results: list) -> dict:
    """Per-edit and total captured / rel_err / swallowed from the ranks' lab_apply_diff results (definitions: vllm_push_ext.py). Each rank holds
    a slice of every edit; the sums are added across ranks, k/v rows replicated over ranks are counted once (applied[i]["counted"]).
    {"captured", "rel_err", "swallowed", "n", "exact_fp32": rel_err < 1e-6, "per_edit": [{"id", "param", ...}]}"""
    per, tot = {}, dict.fromkeys(_SUMS, 0)
    for r in results:
        for a in r["applied"]:
            if not a["on_rank"] or not a.get("counted", True):
                continue
            e = per.setdefault(a["id"], {"param": a["param"], **dict.fromkeys(_SUMS, 0)})
            for k in _SUMS:
                e[k] += a["measure"][k]
                tot[k] += a["measure"][k]
    out = {**_derive(tot), "per_edit": [{"id": i, "param": e["param"], **_derive(e)} for i, e in sorted(per.items())]}
    out["exact_fp32"] = out["rel_err"] < 1e-6
    return out


def route(lora_manifest: dict | None, max_lora_rank: int, dtype: str, prefer: str, tol: float) -> dict:
    """How to serve an edit: {"route": "lora" | "push", "why", "r", "max_rel_err"}. No side effects. Rules in order:
      1. --prefer push -> push (exact merged weights requested)
      2. no LoRA manifest (no --lora-dir) -> push
      3. manifest r > the server's --max-lora-rank (0 = no LoRA on the server) -> push
      4. manifest max_rel_err > tol (the LoRA truncation is too lossy) -> push
      5. otherwise LoRA; on a non-fp32 server the why adds that LoRA keeps dW separate instead of rounding W + dW to the dtype
    --prefer lora never silently pushes: cmd_push exits 8 with the why of rule 2-4."""
    r, err = (lora_manifest or {}).get("r"), (lora_manifest or {}).get("max_rel_err")
    out = lambda rt, why: {"route": rt, "why": why, "r": r, "max_rel_err": err}  # noqa: E731
    if prefer == "push":
        return out("push", "exact merged weights requested (--prefer push)")
    if lora_manifest is None:
        return out("push", "no LoRA adapter given; export one with edit_export_lora to serve the edit without W+dW rounding")
    if r > max_lora_rank:
        return out("push", f"rank {r} exceeds the server's max LoRA rank {max_lora_rank}" + (" (the server has no LoRA)" if not max_lora_rank else ""))
    if err > tol:
        return out("push", f"LoRA truncation rel_err {err:.3g} > tol {tol:g}")
    why = f"exact as LoRA (rank {r}, rel_err {err:.3g})"
    if dtype != "torch.float32":
        why += f"; {dtype} server: LoRA keeps dW separate instead of rounding W+dW"
    return out("lora", why)


def _combined(sha: dict) -> str:
    return hashlib.sha256("\n".join(f"{k}:{v}" for k, v in sorted(sha.items())).encode()).hexdigest()


def _push_cond(url: str, edit_dir: str, label: str, items: list, args, die, lora_r=None) -> tuple:
    """Push one edit directory, evaluate it, restore the base. -> (push info, items); die(code, msg, **extra) exits."""
    d = Path(edit_dir).resolve()
    man = json.loads((d / "manifest.json").read_text())
    layers = sorted({int(m.group(1)) for e in man["edits"] if (m := re.search(r"layers\.(\d+)\.", e["param"]))})
    t = args.timeout

    cache = lambda: _fresh_cache(url, t, die)  # noqa: E731

    def reset():
        return _rpc(url, "lab_reset_to_base", None, t)

    fp0 = _rpc(url, "lab_fingerprint", {"layers": layers}, t)
    try:
        res = _rpc(url, "lab_apply_diff", {"edit_dir": str(d), "scale": args.scale}, t)
    except RuntimeError as e:  # refused (validation happens before any write) or failed halfway: restore whatever was kept
        try:
            reset()
        except RuntimeError:
            pass
        die(6, f"push of {d} refused: {e}")
    agg = aggregate(res)
    dtype = res[0]["dtype"]
    if agg["rel_err"] > args.max_rel_err and not args.allow_lossy:
        reset()
        die(6, f"the server's {dtype} rounding adds noise of {agg['rel_err']:.3g} x the edit's norm (captured {agg['captured']:.3f}, {agg['swallowed']:.1%} of the "
               f"changed entries did not move); serve it as LoRA{f' (rank {lora_r})' if lora_r else ''} or pass --allow-lossy")
    cache()
    got = _eval(url, args.model, items, args)
    rs = reset()
    fp1 = _rpc(url, "lab_fingerprint", {"layers": layers}, t)
    exact = all(r["exact"] for r in rs) and fp1 == fp0  # a rank holding no slice of the edit keeps no base copy: restored=[] is fine there
    cache()
    info = {**{k: agg[k] for k in ("captured", "rel_err", "swallowed", "exact_fp32", "per_edit")},
            "fingerprint_base": [r["combined"] for r in fp0], "fingerprint_edited": [_combined(r["sha"]) for r in res],
            "fingerprint_after_reset": [r["combined"] for r in fp1], "reset_exact": exact, "scale": args.scale, "push_secs": max(r["secs"] for r in res)}
    if not exact:
        die(7, f"the server is NOT back at its base weights after {d}: reset exact={[r['exact'] for r in rs]}, restored={[len(r['restored']) for r in rs]}, "
               f"fingerprints equal={fp1 == fp0}. Restart it before trusting anything.", **{label: info})
    return info, got


def cmd_push(args) -> int:
    t0, url = time.time(), args.url.rstrip("/")
    out = {"url": args.url, "model": args.model, "args": vars(args)}

    def die(code, msg, **extra):  # the partial result (what was measured so far) is written next to the message
        print(msg, file=sys.stderr)
        out.update(error=msg, exit_code=code, push={**out.get("push", {}), **extra})
        Path(args.out).write_text(json.dumps(out, indent=1))
        raise SystemExit(code)

    _reachable(url, args)
    try:
        info = _rpc(url, "lab_info", None, args.timeout)
    except RuntimeError as e:
        die(5, f"push extension not available: {e}\nstart the server with VLLM_SERVER_DEV_MODE=1, --worker-extension-cls vllm_push_ext.LabPushExtension "
               f"and PYTHONPATH=<repo>/examples/vllm")
    i0 = info[0]
    man = json.loads((Path(args.lora_dir) / "lab_lora_manifest.json").read_text()) if args.lora_dir else None
    dec = route(man, args.max_lora_rank, i0["dtype"], args.prefer, args.tol)
    out["push"] = push = {"route": dec["route"], "why": dec["why"], "dtype": i0["dtype"], "tp_size": i0["tp_size"], "vllm": i0.get("vllm"),
                          "info": [{k: v for k, v in i.items() if k != "params"} for i in info]}
    print(f"route={dec['route']}: {dec['why']}")
    if args.prefer == "lora" and dec["route"] != "lora":
        die(8, f"--prefer lora, but the edit cannot be served as LoRA: {dec['why']}")
    items = [json.loads(x) for x in open(args.prompts) if x.strip()] if args.prompts else []
    if items:
        _fresh_cache(url, args.timeout, die)
    conds = {"base": _eval(url, args.model, items, args)}
    if dec["route"] == "lora":
        _load_adapter(url, "edit", str(Path(args.lora_dir).resolve()), args)
        try:
            conds["edit"] = _eval(url, "edit", items, args)
        finally:
            _unload_adapter(url, "edit", args)
    else:
        push["edit"], conds["edit"] = _push_cond(url, args.edit_dir, "edit", items, args, die, dec["r"])
    if args.control_dir:
        push["control"], conds["control"] = _push_cond(url, args.control_dir, "control", items, args, die, dec["r"])
    n_bad = 0
    if dec["route"] == "push" or args.control_dir:  # the weights were touched: the base answers must be back, item by item
        conds["base_after_reset"] = _eval(url, args.model, items, args)
        a, b = ({i["id"]: i for i in conds[c]} for c in ("base", "base_after_reset"))
        n_bad = sum(1 for k in a if "error" in a[k] or "error" in b[k] or a[k]["text"] != b[k]["text"])
    push["n_reset_mismatch"] = n_bad
    out.update(_report(conds, [c for c in ("edit", "control") if c in conds], args), push=push, secs=round(time.time() - t0, 1))
    Path(args.out).write_text(json.dumps(out, indent=1))
    _table(out)
    e = push.get("edit") or {}
    print(f"push: route={dec['route']} captured={e.get('captured', float('nan')):.4f} rel_err={e.get('rel_err', float('nan')):.3g} "
          f"swallowed={e.get('swallowed', float('nan')):.3f} reset_exact={e.get('reset_exact')} n_reset_mismatch={n_bad}")
    if n_bad:
        die(7, f"{n_bad} of {len(items)} base answers differ after the reset: the server is not at its base weights")
    return 0


# ---------------------------------------------------------------------------------------------- make-prompts
def cmd_make_prompts(args) -> int:
    """The gate's built-in side-check material (chat / agent prompts, capability items) plus, with --items, your own task
    prompts: a .jsonl file with one {"text": ..., "answer": optional expected continuation, "id": optional} per line (the
    text items of a dataset_add file work as they are), group "items"."""
    from interpctl.ops_edit import AGENT, CAPABILITY, CHAT

    rows = []
    if args.items:
        for i, line in enumerate(x for x in Path(args.items).read_text().splitlines() if x.strip()):
            it = json.loads(line)
            it = {"text": it} if isinstance(it, str) else it
            row = {"id": str(it.get("id", f"item_{i}")), "prompt": it["text"], "group": "items", "kind": "item"}
            if it.get("answer") is not None:
                row["answer"] = it["answer"]
            rows.append(row)
    for kind, texts in (("chat", CHAT), ("agent", AGENT)):
        rows += [{"id": f"{kind}_{i}", "messages": [{"role": "user", "content": t}], "group": kind, "kind": kind} for i, t in enumerate(texts)]
    for i, (cat, prompt, opts) in enumerate(CAPABILITY[:args.n_cap]):
        rows.append({"id": f"cap_{i}", "prompt": prompt, "answer": opts[0], "group": cat, "kind": "capability"})
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} prompts to {args.out}")
    return 0


def _common(p, prompts_required: bool):
    p.add_argument("--url", required=True)
    p.add_argument("--model", required=True, help="served model name of the base model")
    p.add_argument("--prompts", required=prompts_required)
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--chat", action="store_true", help="send every prompt through /v1/chat/completions")
    p.add_argument("--chat-kwargs", default='{"enable_thinking": false}', help="JSON chat_template_kwargs for chat requests ('' = none)")
    p.add_argument("--ngram", type=int, default=4)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--timeout", type=float, default=600)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out", required=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    mp = sub.add_parser("make-prompts")
    mp.add_argument("--out", required=True)
    mp.add_argument("--items", help="optional .jsonl of task prompts ({text, answer?, id?} per line)")
    mp.add_argument("--n-cap", type=int, default=40)
    r = sub.add_parser("run")
    _common(r, True)
    r.add_argument("--adapter", action="append", default=[], metavar="NAME=PATH")
    r.add_argument("--no-load", action="store_true", help="adapters are already loaded on the server: do not load or unload them")
    pu = sub.add_parser("push", formatter_class=argparse.RawDescriptionHelpFormatter, description=PUSH_HELP)
    _common(pu, False)
    pu.add_argument("--edit-dir", required=True, help="edit_export directory (absolute, on a filesystem the server's workers can read)")
    pu.add_argument("--lora-dir", help="edit_export_lora directory of the same edit: lets route() serve it as LoRA")
    pu.add_argument("--control-dir", help="edit_export directory of a control edit; always pushed (so it shares the edit's rounding), condition 'control'")
    pu.add_argument("--max-lora-rank", type=int, default=0, help="the server's --max-lora-rank (0 = the server has no LoRA)")
    pu.add_argument("--prefer", choices=("auto", "lora", "push"), default="auto")
    pu.add_argument("--tol", type=float, default=1e-3, help="largest LoRA truncation rel_err route() accepts")
    pu.add_argument("--max-rel-err", type=float, default=0.05, help="exit 6 when the pushed edit's rel_err (rounding noise / edit norm) is above this (unless --allow-lossy)")
    pu.add_argument("--allow-lossy", action="store_true", help="evaluate the push even when rel_err > --max-rel-err")
    pu.add_argument("--scale", type=float, default=1.0, help="push this multiple of the edit's diffs (dose-response)")
    a = ap.parse_args(argv)
    return {"make-prompts": cmd_make_prompts, "run": cmd_run, "push": cmd_push}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
