"""Default dtype by fit: float32 when the model fits in device memory in fp32, else bfloat16 (see `choose_dtype`).

bf16 quantises logits (~0.125-0.25 at magnitude ~20) and its errors accumulate over layers, so two mathematically identical
computations of a metric differ by up to ~0.5 logit and exact identities fail; fp32 holds them to ~1e-5. A user who does not
read the docs should therefore get fp32 whenever the model fits, and be told when it does not."""

from __future__ import annotations

import json
import os
import struct
import sys

import torch

# fp32 weights need 4 bytes per parameter. Activations, KV cache of the prefix-reuse sweeps (Engine.kv_budget) and batch rows
# need more on top: the estimate is  FIT_FACTOR * 4 * n_params + FIT_MARGIN.
FIT_FACTOR = 1.2
FIT_MARGIN = 2 * 2**30  # bytes (CUDA / MPS context, allocator fragmentation, a few batched rows of activations)
_ST_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}


def fp32_need_bytes(n_params: int) -> float:
    """Device memory to run a model of n_params parameters in float32: FIT_FACTOR * 4 B * n_params + FIT_MARGIN."""
    return FIT_FACTOR * 4 * n_params + FIT_MARGIN


def _gb(x: float) -> str:
    return f"{x / 1e9:.1f} GB"


def _st_header_params(path: str) -> int:
    """Parameter count from a .safetensors file's JSON header (no tensor data is read)."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        hdr = json.loads(f.read(n))
    total = 0
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        cnt = 1
        for s in v["shape"]:
            cnt *= int(s)
        total += cnt
    return total


def _local_dir(model: str) -> str | None:
    """The model's directory: the path itself, or its snapshot in the local Hub cache (no network)."""
    if os.path.isdir(model):
        return model
    try:
        from huggingface_hub import snapshot_download

        return snapshot_download(model, local_files_only=True, allow_patterns=["*.json", "*.safetensors"])
    except Exception:
        return None


def _params_from_safetensors(model: str) -> int | None:
    """Parameter count from safetensors headers: a local directory / cached snapshot first, else the Hub's metadata (HTTP range
    requests for the headers, no weights). None when the checkpoint has no safetensors files or the Hub is unreachable."""
    d = _local_dir(model)
    if d:
        try:
            files = sorted(f for f in os.listdir(d) if f.endswith(".safetensors"))
            idx = os.path.join(d, "model.safetensors.index.json")
            if os.path.exists(idx):  # every shard the index names must be present, else the count would be partial
                with open(idx) as fh:
                    need = set(json.load(fh)["weight_map"].values())
                if not need <= set(files):
                    files = []
                else:
                    files = sorted(need)
            if files:
                return sum(_st_header_params(os.path.join(d, f)) for f in files)
        except Exception:
            pass
    if os.path.isdir(model):
        return None
    try:
        from huggingface_hub import get_safetensors_metadata

        md = get_safetensors_metadata(model)
        n = sum(md.parameter_count.values())
        return int(n) if n else None
    except Exception:
        return None


def _params_from_config(model: str) -> int | None:
    """Parameter count of the architecture built on the meta device from the config alone (no weights, no memory)."""
    try:
        from transformers import AutoConfig, AutoModelForCausalLM

        cfg = AutoConfig.from_pretrained(model)
        with torch.device("meta"):
            hf = AutoModelForCausalLM.from_config(cfg)
        return int(sum(p.numel() for p in hf.parameters()))
    except Exception:
        return None


def count_params(model: str) -> tuple[int | None, str]:
    """(number of parameters or None, where it came from). Mock test models are tiny and count as 0."""
    from . import arch
    from ._util import MOCK_MODEL

    if model == MOCK_MODEL or model in arch.MOCKS or model.startswith("mock-"):
        return 0, "test model"
    n = _params_from_safetensors(model)
    if n:
        return n, "safetensors headers"
    n = _params_from_config(model)
    if n:
        return n, "config (meta device)"
    return None, "unknown"


def free_memory(device: str) -> tuple[float | None, str]:
    """(free bytes on the accelerator or None, how it was read)."""
    try:
        if device.startswith("cuda"):
            free, _total = torch.cuda.mem_get_info(torch.device(device))
            return float(free), "torch.cuda.mem_get_info"
        if device == "mps":
            rec = getattr(torch.mps, "recommended_max_memory", None)
            used = getattr(torch.mps, "driver_allocated_memory", None)
            if rec is None or used is None:
                return None, "this torch has no torch.mps.recommended_max_memory / driver_allocated_memory"
            return max(0.0, float(rec()) - float(used())), "torch.mps.recommended_max_memory - driver_allocated_memory"
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"
    return None, f"no memory query for device {device!r}"


def choose_dtype(model: str, device: str, dtype: str | None) -> dict:
    """Decide the model dtype. An explicit `dtype` always wins. Otherwise: cpu -> float32; cuda / mps -> float32 if the model
    fits in fp32 (fp32_need_bytes vs the device's free memory), else bfloat16; when the parameter count or the free memory
    cannot be read, bfloat16 (the former default) and the reason says so.
    Returns {"dtype", "chosen": "auto" | "explicit", "reason", "warning"?, ...numbers when known}."""
    if dtype:
        return {"dtype": dtype, "chosen": "explicit", "reason": f"dtype={dtype} given"}
    if device == "cpu":
        return {"dtype": "float32", "chosen": "auto", "reason": "cpu: float32"}
    warn = ("bf16 is not exact: logits are quantised (~0.125-0.25) and identities hold only to ~0.5 logit; "
            "for numbers you report, pass --dtype float32 on a device with more memory")
    n, src = count_params(model)
    if n is None:
        return {"dtype": "bfloat16", "chosen": "auto", "warning": warn,
                "reason": "could not estimate the model size (no safetensors metadata, config not loadable): bfloat16, the old default"}
    free, how = free_memory(device)
    if free is None:
        return {"dtype": "bfloat16", "chosen": "auto", "n_params": n, "warning": warn,
                "reason": f"could not read free memory on {device} ({how}): bfloat16, the old default"}
    need = fp32_need_bytes(n)
    info = {"n_params": n, "fp32_need_gb": round(need / 1e9, 2), "free_gb": round(free / 1e9, 2), "params_from": src}
    txt = f"fp32 needs ~{_gb(need)} ({n / 1e9:.2f}B params x 4 B x {FIT_FACTOR} + {FIT_MARGIN / 2**30:.0f} GiB), {_gb(free)} free"
    if need <= free:
        return {"dtype": "float32", "chosen": "auto", "reason": txt, **info}
    return {"dtype": "bfloat16", "chosen": "auto", "reason": txt, "warning": warn, **info}


def warn(msg: str) -> None:
    print(f"interpctl warning: {msg}", file=sys.stderr, flush=True)
