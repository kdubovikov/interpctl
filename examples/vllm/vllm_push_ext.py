"""vLLM worker extension: push a interpctl edit_export directory (weight diffs, also non-low-rank ones) into the parameters of a
running vLLM 0.30.0 server, measure what the server's dtype kept of the edit, and restore the base weights bit-exactly.
Driven by `python examples/vllm/vllm_eval.py push` (standard library client); see its `push -h`.

Server (verified against vllm 0.30.0; every vLLM-derived string is in VLLM below):
  VLLM_SERVER_DEV_MODE=1 PYTHONPATH=$PWD/examples/vllm vllm serve <model> --worker-extension-cls vllm_push_ext.LabPushExtension ...
  VLLM_SERVER_DEV_MODE=1   exposes POST /collective_rpc and POST /reset_prefix_cache (both are dev-mode only);
  --worker-extension-cls   mixes LabPushExtension into every GPU worker (all TP ranks); the module must be importable in the worker
                           process, hence PYTHONPATH (no project imports here: the vLLM env does not have interpctl);
  --enforce-eager          only if the real check shows that in-place parameter writes are not seen by the CUDA-graph / compiled
                           forward (they should be: the storage pointers do not change).
Every method takes ONE JSON string (collective_rpc passes strings only) and returns a JSON-able dict; each TP rank answers separately.

captured. bf16 keeps 8 significant bits, so a weight entry w moves in steps of ~|w| 2^-8. The server stores bf16(W + dW), not W + dW: entries
with |dW| below half a step do not move at all ("swallowed"), the others move by a rounded amount dW'. For the intended diff dW and the
realised one dW' = W_after - W_before over the edited entries:
  captured  = <dW, dW'> / ||dW||^2          1 = every entry moved by exactly dW; the fraction of dW's energy realised along dW
  rel_err   = ||dW' - dW|| / ||dW||         0 = exact (fp32 servers: ~1e-7)
  swallowed = #(dW != 0 and dW' == 0) / #(dW != 0)
Rounding is unbiased, so captured stays near 1 even when the rounding noise dwarfs a small edit: the client gates on rel_err (--max-rel-err), not captured.
A LoRA adapter never rounds W + dW (vLLM adds x A^T B^T to the output), so for a small edit on a bf16 server LoRA is the more faithful way
to serve it; push is for edits LoRA cannot carry (dense / high-rank) or when the merged weights are wanted. Routing: vllm_eval.py route().

Methods (spec dicts are JSON): lab_info, lab_apply_diff {"edit_dir", "scale", "edits", "check_shapes"}, lab_reset_to_base {"drop"},
lab_fingerprint {"names" | "layers"}. Pure functions first (hf_to_vllm, map_region, region_delta, apply_block, measure, sha_tensor)."""

from __future__ import annotations

import functools
import hashlib
import json
import re
import time
from pathlib import Path

import torch

# everything that comes from vLLM's code (vllm 0.30.0): fused parameter names, the extension hooks' contract, the TP layout
VLLM = {
    "version": "0.30.0",
    "extension": "vllm_push_ext.LabPushExtension",
    "packed": {"q_proj": ("qkv_proj", "q"), "k_proj": ("qkv_proj", "k"), "v_proj": ("qkv_proj", "v"),  # qwen3.py packed_modules_mapping
               "gate_proj": ("gate_up_proj", "gate"), "up_proj": ("gate_up_proj", "up"), "o_proj": ("o_proj", ""), "down_proj": ("down_proj", "")},
    "param_re": r"model\.layers\.(\d+)\.(self_attn|mlp)\.([a-z_]+_proj)\.weight",   # decoder-layer Linear weights (HF and vLLM names alike)
    "row_parallel": ("o_proj", "down_proj"),   # RowParallelLinear: dim 1 is sharded; every other Linear shards dim 0
    "lora_wrap": ".base_layer",                # with --enable-lora every Linear is wrapped: its weight is named <module>.base_layer.weight
    "edit_format": ("interpctl-edit/", "interpctl-edit/"),      # prefix of manifest["format"] (written by ops_edit.op_edit_export)
}
HF_RE = re.compile(VLLM["param_re"])


# ---------------------------------------------------------------------------------------------- pure functions
def hf_to_vllm(hf_param: str, cfg: dict | None = None) -> tuple[str, str]:
    """HF parameter name -> (vLLM parameter name, part): "model.layers.3.self_attn.k_proj.weight" ->
    ("model.layers.3.self_attn.qkv_proj.weight", "k"); o_proj / down_proj map to themselves with part ""; gate_proj / up_proj ->
    gate_up_proj with part "gate" | "up". ValueError for anything else (embeddings, lm_head, norms)."""
    m = HF_RE.fullmatch(hf_param)
    if not m or m.group(3) not in VLLM["packed"]:
        raise ValueError(f"cannot push {hf_param!r}: push covers decoder-layer Linear weights only "
                         f"(q_proj k_proj v_proj o_proj gate_proj up_proj down_proj)")
    fused, part = VLLM["packed"][m.group(3)]
    return f"model.layers.{m.group(1)}.{m.group(2)}.{fused}.weight", part


def hf_shape(hf_param: str, cfg: dict) -> list[int]:
    """[out, in] of an HF Linear weight implied by cfg = {"H", "nkv", "hd", "d", "I"}."""
    kind = HF_RE.fullmatch(hf_param).group(3)
    return {"q_proj": [cfg["H"] * cfg["hd"], cfg["d"]], "k_proj": [cfg["nkv"] * cfg["hd"], cfg["d"]], "v_proj": [cfg["nkv"] * cfg["hd"], cfg["d"]],
            "o_proj": [cfg["d"], cfg["H"] * cfg["hd"]], "gate_proj": [cfg["I"], cfg["d"]], "up_proj": [cfg["I"], cfg["d"]],
            "down_proj": [cfg["d"], cfg["I"]]}[kind]


def _idx(sp, n: int) -> torch.Tensor:
    """Manifest selector (None | {"start","end"} | index list) -> LongTensor of indices."""
    if sp is None:
        return torch.arange(n)
    if isinstance(sp, dict):
        return torch.arange(sp["start"], sp["end"])
    return torch.tensor(sp, dtype=torch.long)


def _local_rows(part: str, cfg: dict, t: int, tp: int):
    """(first HF row on rank t, one past the last, row offset of `part` inside the fused parameter, replica?, counted?) for a
    column-parallel part. q: H/tp heads per rank; k/v: nkv/tp heads, or one head shared by tp/nkv ranks when tp >= nkv (the replicas;
    only the first rank of each group is `counted`); gate/up: I/tp rows each, gate then up inside gate_up."""
    hd = cfg["hd"]
    if part in ("gate", "up"):
        il = cfg["I"] // tp
        return t * il, (t + 1) * il, (il if part == "up" else 0), False, True
    if cfg["H"] % tp:
        raise ValueError(f"H={cfg['H']} is not divisible by tp_size={tp}")
    hl = cfg["H"] // tp
    nl = max(cfg["nkv"] // tp, 1)
    if part == "q":
        return t * hl * hd, (t + 1) * hl * hd, 0, False, True
    reps = max(tp // cfg["nkv"], 1)
    first = (t // reps) * hd if tp >= cfg["nkv"] else t * nl * hd
    return first, first + nl * hd, (hl * hd if part == "k" else (hl + nl) * hd), reps > 1, t % reps == 0


def map_region(hf_param: str, rows, cols, shape: list[int], cfg: dict, tp_rank: int, tp_size: int) -> dict | None:
    """The slice of a manifest region (rows / cols selectors over the HF parameter of full shape `shape` [out, in]) that lives on TP
    rank tp_rank, in the fused parameter's local coordinates:
      {"vparam", "part", "rows_local", "cols_local" (LongTensors into the vLLM parameter), "rows_keep", "cols_keep" (indices into the
       region's own rows / cols that are on this rank), "replica" (k/v rows held by several ranks), "counted" (this rank's measure is
       the one aggregate() keeps)}
    or None when no element of the region is on this rank. q/k/v and gate/up are column-parallel (rows split, qkv / gate_up fused);
    o_proj / down_proj are row-parallel (columns split)."""
    vparam, part = hf_to_vllm(hf_param, cfg)
    if list(shape) != hf_shape(hf_param, cfg):
        raise ValueError(f"{hf_param}: shape {list(shape)} != {hf_shape(hf_param, cfg)} implied by the model config")
    r, c = _idx(rows, shape[0]), _idx(cols, shape[1])
    replica, counted = False, True
    if HF_RE.fullmatch(hf_param).group(3) in VLLM["row_parallel"]:
        cl = shape[1] // tp_size
        first, last = tp_rank * cl, (tp_rank + 1) * cl
        ck = (c >= first) & (c < last)
        rk, rows_local, cols_local = torch.arange(len(r)), r, c[ck] - first
        ck = ck.nonzero().flatten()
    else:
        first, last, off, replica, counted = _local_rows(part, cfg, tp_rank, tp_size)
        rk = ((r >= first) & (r < last)).nonzero().flatten()
        rows_local, cols_local, ck = r[rk] - first + off, c, torch.arange(len(c))
    if len(rk) == 0 or len(ck) == 0:
        return None
    return {"vparam": vparam, "part": part, "rows_local": rows_local, "cols_local": cols_local, "rows_keep": rk, "cols_keep": ck,
            "replica": replica, "counted": counted}


def region_delta(e: dict, T: dict) -> torch.Tensor:
    """fp32 [nr, nc] delta of one manifest edit: T["e<id>.delta"] or alpha * outer(u, v) (the rule of ops_edit._delta)."""
    if e["rep"] == "delta":
        return T[f"e{e['id']}.delta"].float()
    return float(e["alpha"]) * (T[f"e{e['id']}.u"].float()[:, None] * T[f"e{e['id']}.v"].float()[None, :])


def measure(intended: torch.Tensor, realised: torch.Tensor) -> dict:
    """Sums over one block (float64, JSON-able) that aggregate() in vllm_eval.py combines into captured / rel_err / swallowed."""
    a, b = intended.double(), realised.double()
    nz = a != 0
    return {"n": a.numel(), "ss_int": float((a * a).sum()), "ss_real": float((b * b).sum()), "dot": float((a * b).sum()),
            "ss_err": float(((b - a) ** 2).sum()), "n_nonzero_int": int(nz.sum()), "n_swallowed": int((nz & (b == 0)).sum()),
            "max_abs_int": float(a.abs().max()) if a.numel() else 0.0, "max_abs_real": float(b.abs().max()) if b.numel() else 0.0}


def apply_block(p: torch.Tensor, m: dict, delta: torch.Tensor, scale: float) -> dict:
    """In place on the vLLM parameter p (any dtype): p[region] = (p[region].float() + delta[keep] * scale).to(p.dtype) through one
    advanced-index assignment (the rounding of ops_edit._apply_diff). Returns measure(intended, realised) with realised = the change
    the dtype actually kept."""
    sub = (delta[m["rows_keep"]][:, m["cols_keep"]] * scale).to(p.device)
    ri, ci = m["rows_local"].to(p.device)[:, None], m["cols_local"].to(p.device)[None, :]
    old = p[ri, ci].float()
    p[ri, ci] = (old + sub).to(p.dtype)
    return measure(sub, p[ri, ci].float() - old)


def sha_tensor(t: torch.Tensor) -> str:
    """sha256 over f"{dtype}{shape}" + the contiguous bytes (the recipe of ops_edit._sha)."""
    a = t.detach().cpu().contiguous().flatten()
    return hashlib.sha256(f"{a.dtype}{tuple(t.shape)}".encode() + a.view(torch.uint8).numpy().tobytes()).hexdigest()


def layer_params(model) -> dict:
    """{canonical name: parameter} of the decoder Linear weights of a vLLM model (the LoRA wrapper's ".base_layer" is dropped from the name).
    ValueError, listing sample names, when there are none (the naming of this vLLM version differs from VLLM)."""
    P = {n.replace(VLLM["lora_wrap"], ""): p for n, p in model.named_parameters()}
    out = {n: p for n, p in P.items() if HF_RE.fullmatch(n)}
    if not out:
        raise ValueError(f"no decoder Linear weights found in the model; parameter names look like {sorted(P)[:6]}")
    return out


def _combined(sha: dict) -> str:
    return hashlib.sha256("\n".join(f"{k}:{v}" for k, v in sorted(sha.items())).encode()).hexdigest()


# ---------------------------------------------------------------------------------------------- the worker extension
def _safe(f):
    """A failing method answers {"error": text}: the server's own reply to a worker exception is an empty "collective_rpc method failed"."""
    @functools.wraps(f)
    def g(self, *a, **k):
        try:
            return f(self, *a, **k)
        except Exception as e:  # noqa: BLE001
            return {"error": f"{type(e).__name__}: {e}", "tp_rank": getattr(self, "rank", None)}
    return g


class LabPushExtension:
    """vLLM worker extension (--worker-extension-cls vllm_push_ext.LabPushExtension): push a interpctl edit_export directory into
    this worker's parameters, measure what the server dtype kept of it, restore the base. Every method takes one JSON string and
    returns a JSON-able dict (collective_rpc passes strings only and runs the method on every TP rank). No __init__: the class is
    mixed into a live worker, so state is created on first use and every attribute is prefixed lab_."""

    @_safe
    def lab_info(self, spec: str = "{}") -> dict:
        """{"rank", "tp_rank", "tp_size", "dtype", "model", "cfg": {"H","nkv","hd","d","I","L"}, "params": {name: shape} of every decoder
        Linear weight, "touched": names with a kept base copy, "vllm": version}."""
        from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
        import vllm

        with torch.inference_mode():
            P = layer_params(self.model_runner.get_model())
            hc = self.vllm_config.model_config.hf_config
            cfg = {"H": hc.num_attention_heads, "nkv": hc.num_key_value_heads, "hd": getattr(hc, "head_dim", None) or hc.hidden_size // hc.num_attention_heads,
                   "d": hc.hidden_size, "I": hc.intermediate_size, "L": hc.num_hidden_layers}
            return {"rank": self.rank, "tp_rank": get_tensor_model_parallel_rank(), "tp_size": get_tensor_model_parallel_world_size(),
                    "dtype": str(next(iter(P.values())).dtype), "model": self.vllm_config.model_config.model, "cfg": cfg,
                    "params": {n: list(p.shape) for n, p in P.items()}, "touched": sorted(getattr(self, "lab_base", None) or {}), "vllm": vllm.__version__}

    @_safe
    def lab_apply_diff(self, spec: str) -> dict:
        """spec {"edit_dir", "scale": 1.0, "edits": null | [ids]}: read manifest.json + diffs.safetensors from the shared filesystem and add
        every edit's diff (x scale) to this rank's slice of the fused parameters, in manifest order (diffs are additive; two pushes
        without lab_reset_to_base compose). All mappings are validated before the first write; a failure returns {"error": text}.
        The first touch of a parameter keeps a clone of it. Returns {"applied": [{"id","param","vparam","part","replica","counted",
        "on_rank","measure"}], "touched", "base_sha" (the server's own, the manifest's base_sha256 is of another dtype), "sha" (after),
        "dtype", "tp_rank", "tp_size", "secs"}."""
        from safetensors.torch import load_file
        from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size

        t0 = time.time()
        s = json.loads(spec)
        d, tp, t = Path(s["edit_dir"]), get_tensor_model_parallel_world_size(), get_tensor_model_parallel_rank()
        man = json.loads((d / "manifest.json").read_text())
        with torch.inference_mode():
            P = layer_params(self.model_runner.get_model())
            info = self.lab_info()
            if not str(man.get("format", "")).startswith(VLLM["edit_format"]):
                return {"error": f"unknown edit format {man.get('format')!r}", "tp_rank": t}
            want = None if s.get("edits") is None else {int(i) for i in s["edits"]}
            plan = []
            try:  # validate everything first: no partial application
                for e in man["edits"]:
                    if want is not None and e["id"] not in want:
                        continue
                    m = map_region(e["param"], e["rows"], e["cols"], man["params"][e["param"]]["shape"], info["cfg"], t, tp)
                    if m is not None and m["vparam"] not in P:
                        raise ValueError(f"{e['param']} maps to {m['vparam']}, which this server does not have (params: lab_info)")
                    plan.append((e, m))
            except (ValueError, KeyError) as ex:
                return {"error": f"{type(ex).__name__}: {ex}", "tp_rank": t}
            T = load_file(str(d / "diffs.safetensors"))
            base = self.__dict__.setdefault("lab_base", {})
            applied, scale = [], float(s.get("scale", 1.0))
            for e, m in plan:
                ent = {"id": e["id"], "param": e["param"], "on_rank": m is not None}
                if m is None:
                    applied.append({**ent, "vparam": hf_to_vllm(e["param"])[0], "part": hf_to_vllm(e["param"])[1], "replica": False, "counted": False,
                                    "measure": None})
                    continue
                p = P[m["vparam"]].data
                if m["vparam"] not in base:
                    base[m["vparam"]] = p.clone()
                applied.append({**ent, "vparam": m["vparam"], "part": m["part"], "replica": m["replica"], "counted": m["counted"],
                                "measure": apply_block(p, m, region_delta(e, T), scale)})
            names = sorted({a["vparam"] for a in applied if a["on_rank"]})
            return {"applied": applied, "touched": names, "base_sha": {n: sha_tensor(base[n]) for n in names},
                    "sha": {n: sha_tensor(P[n].data) for n in names}, "dtype": info["dtype"], "tp_rank": t, "tp_size": tp,
                    "secs": round(time.time() - t0, 2)}

    @_safe
    def lab_reset_to_base(self, spec: str = "{}") -> dict:
        """Copy every kept base copy back into its parameter (in place, bit-exact). {"restored": [names], "sha": {name: sha after},
        "base_sha": {name: sha of the kept copy}, "exact": all equal}. The copies are kept for the next push; spec {"drop": true} frees them."""
        s = json.loads(spec)
        with torch.inference_mode():
            P = layer_params(self.model_runner.get_model())
            base = self.__dict__.setdefault("lab_base", {})
            for n, b in base.items():
                P[n].data.copy_(b)
            sha, bsha = {n: sha_tensor(P[n].data) for n in base}, {n: sha_tensor(b) for n, b in base.items()}
            out = {"restored": sorted(base), "sha": sha, "base_sha": bsha, "exact": sha == bsha}
            if s.get("drop"):
                base.clear()
            return out

    @_safe
    def lab_fingerprint(self, spec: str = "{}") -> dict:
        """spec {"names": [vllm param names]} or {"layers": [ints]} (every decoder Linear weight of those layers); default: the touched
        parameters. -> {"sha": {name: sha}, "combined": sha256 of the sorted name:sha lines}."""
        s = json.loads(spec)
        with torch.inference_mode():
            P = layer_params(self.model_runner.get_model())
            if s.get("names") is not None:
                names = list(s["names"])
            elif s.get("layers") is not None:
                names = [n for n in P if int(HF_RE.fullmatch(n).group(1)) in {int(x) for x in s["layers"]}]
            else:
                names = list(getattr(self, "lab_base", None) or {})
            sha = {n: sha_tensor(P[n].data) for n in sorted(names)}
            return {"sha": sha, "combined": _combined(sha)}
