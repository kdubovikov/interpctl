"""Kernel dispatcher, kernel ivs, kernel_sweep and prefix reuse on the fla mocks: the tests
of tests/test_lab_state.py on tiny random fla DeltaNet / Gated DeltaNet / RWKV-7 models, plus prefix reuse vs whole rows for
head_sweep / kernel_sweep (FLACache) and the kernel `o` override vs head_sweep on DeltaNet (no output gate).
Needs fla (the `fla` extra) and CUDA: `pip install '.[fla]' && pytest tests/test_lab_state_fla.py`."""

import numpy as np
import pytest
import torch

pytest.importorskip("fla")
if not torch.cuda.is_available():
    pytest.skip("fla kernels need CUDA", allow_module_level=True)

from . import test_lab_linear as L  # noqa: E402
from . import test_lab_state as T  # noqa: E402

globals().update({k: v for k, v in vars(T).items() if k.startswith("test_")})  # the same tests, run on the fla mocks
FLA = ["mock-fla-delta", "mock-fla-gdn", "mock-fla-rwkv7"]


@pytest.fixture(scope="module", params=FLA)
def eng(request, tmp_path_factory):
    from interpctl.engine import Engine

    try:
        e = Engine(request.param, device="cuda", dtype="float32", workdir=str(tmp_path_factory.mktemp("lab_state_fla")))
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")
    L.init_toy(e)
    return e


def test_info_reports_prefix_cache(eng):
    assert eng.op_info()["prefix_cache"] is True and eng.arch.reuse_reason is None


@pytest.mark.parametrize("op", ["head_sweep", "kernel_sweep"])
def test_prefix_reuse_vs_whole_rows(eng, op):
    kw = {"head_sweep": {}, "kernel_sweep": {"arg": "q", "per_head": True}}[op]
    on = getattr(eng, "op_" + op)("r_src", "r_dst", **kw)
    eng.prefix_reuse = False
    try:
        off = getattr(eng, "op_" + op)("r_src", "r_dst", **kw)
    finally:
        eng.prefix_reuse = True
    a, b = np.load(on["array"]), np.load(off["array"])
    assert on["prefix_reuse"] is True and off["prefix_reuse"] is False and "reuse_reason" not in on
    assert np.isfinite(a).all() and np.abs(a).max() > 1e-4 and np.abs(a - b).max() <= 1e-5


def test_kernel_o_override_equals_head_sweep_without_output_gate(eng):
    if eng.model_name != "mock-fla-delta":
        pytest.skip("DeltaNet has no output gate: the o_proj-input slice is o_norm(o), so the two patches coincide")
    ks = np.load(eng.op_kernel_sweep("r_src", "r_dst", arg="o", per_head=True)["array"])
    hs = np.load(eng.op_head_sweep("r_src", "r_dst")["array"])
    assert np.abs(ks - hs).max() <= 1e-5
