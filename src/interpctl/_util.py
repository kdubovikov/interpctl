"""Small helpers shared by the ops: device choice, the tiny-model tokenizer, and the cluster bootstrap."""

from __future__ import annotations

import numpy as np
import torch

MOCK_MODEL = "mock-tiny-qwen3"  # random tiny Qwen3 (test model; Engine builds it, no weights are downloaded)
MOCK_TOKENIZER = "Qwen/Qwen3-1.7B"  # tokenizer files only (a few MB from the Hub on first use); never the model weights


def pick_device(device: str | None = None) -> str:
    if device:
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def cluster_bootstrap(groups: np.ndarray, stat, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    """Percentile CI of `stat(index_array)` resampling whole groups (clusters) with replacement.

    `stat` receives an index array into the original rows (with repeats) and returns a float.
    """
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    members = {g: np.nonzero(groups == g)[0] for g in uniq}
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([members[g] for g in pick])
        v = stat(idx)
        if v is not None and np.isfinite(v):
            vals.append(v)
    if not vals:
        return None
    return [float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))]
