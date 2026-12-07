"""Controls and the mixer receiver on the fla mocks: the tests of
tests/test_lab_controls_linear.py on tiny random fla DeltaNet / Gated DeltaNet / RWKV-7 / transformer models, plus RWKV-7's
full-patch error without v_first. Needs fla (the `fla` extra) and CUDA:
`pip install '.[fla]' && pytest tests/test_lab_controls_fla.py`."""

import pytest
import torch

pytest.importorskip("fla")
if not torch.cuda.is_available():
    pytest.skip("fla kernels need CUDA", allow_module_level=True)

from . import test_lab_controls_linear as T  # noqa: E402
from . import test_lab_linear as L  # noqa: E402

globals().update({k: v for k, v in vars(T).items() if k.startswith("test_")})  # the same tests, run on the fla mocks
FLA = ["mock-fla-delta", "mock-fla-gdn", "mock-fla-rwkv7", "mock-fla-transformer"]


@pytest.fixture(scope="module", params=FLA)
def eng(request, tmp_path_factory):
    from interpctl.engine import Engine

    try:
        e = Engine(request.param, device="cuda", dtype="float32", workdir=str(tmp_path_factory.mktemp("lab_controls_fla")))
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")
    L.init_toy(e)
    with torch.no_grad():  # long memory and a loud mixer output
        for m in e.arch.mixer:
            if hasattr(m, "A_log"):
                m.A_log.fill_(-3.0)
            if e.arch.family != "fla_softmax":
                m.o_proj.weight.mul_(4.0)
    e.cache.clear()
    return e


def test_rwkv7_full_patch_needs_vfirst(eng):
    if eng.arch.family != "fla_rwkv7":
        pytest.skip("RWKV-7 only")
    r = eng.op_controls(which="patch", src="r_src", dst="r_dst")["controls"]["patch"]
    for f in r["full_patch"]:
        assert f["abs_err"] <= 1e-5 and f["abs_err_without_vfirst"] > 1e-3 and f["vfirst_channel_real"]
