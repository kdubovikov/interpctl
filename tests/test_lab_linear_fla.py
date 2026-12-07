"""Lab on fla models: the tests of tests/test_lab_linear.py on tiny random fla
DeltaNet / Gated DeltaNet / RWKV-7 / transformer models, plus the fla-specific checks (fused norms, mask drop, RWKV-7 v_first).
Needs fla (the `fla` extra) and CUDA: `pip install '.[fla]' && pytest tests/test_lab_linear_fla.py`.
Identities hold to 1e-5 across batch shapes on a GPU (test_lab_linear.tol)."""

import copy

import pytest
import torch

pytest.importorskip("fla")
if not torch.cuda.is_available():
    pytest.skip("fla kernels need CUDA", allow_module_level=True)

from . import test_lab_linear as T  # noqa: E402

globals().update({k: v for k, v in vars(T).items() if k.startswith("test_")})  # the same tests, run on the fla mocks
FLA = [k for k in T.SHAPES if k.startswith("mock-fla")]


@pytest.fixture(scope="module", params=FLA)
def eng(request, tmp_path_factory):
    from interpctl.engine import Engine

    try:
        e = Engine(request.param, device="cuda", dtype="float32", workdir=str(tmp_path_factory.mktemp("lab_fla")))
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")
    T.init_toy(e)
    return e


def test_fuse_norm_false_matches_fused(eng):
    """fuse_norm=False (the lab's load) changes the logits by <= 1e-5 relative against the fused-norm model."""
    cfg = copy.deepcopy(eng.hf.config)
    cfg.fuse_norm = True
    fused = type(eng.hf)(cfg).to("cuda").eval()
    fused.load_state_dict(eng.hf.state_dict())
    x = torch.tensor([eng.ctx["r_src"]["ids"]], device="cuda")
    a = eng.hf(input_ids=x, use_cache=False).logits.float()
    b = fused(input_ids=x, use_cache=False).logits.float()
    assert (a - b).abs().max() / a.abs().max() <= 1e-5


def test_mask_is_dropped_for_fla(eng):
    """Any attention_mask makes fla go varlen; the engine's hook removes it (padded rows are causal-safe)."""
    seen = []  # registered after the engine's position hook, so it sees the kwargs the model gets
    h = eng.base.register_forward_pre_hook(lambda m, a, kw: seen.append(kw.get("attention_mask")), with_kwargs=True)
    try:
        eng._forward([eng.ctx["r_src"]["ids"], eng.ctx["r_dst"]["ids"][:19]], [[], []])
    finally:
        h.remove()
    assert seen and all(x is None for x in seen)


def test_rwkv7_resid_patch_carries_v_first(eng):
    if eng.arch.family != "fla_rwkv7":
        pytest.skip("RWKV-7 only")
    c = eng.ctx["r_dst"]
    m = eng._metric(c, None)
    riv = eng._resolve_ivs(c, [T.iv("resid", 0, "r_src")])
    assert all("vf" in r for r in riv)
    with_vf = eng._eval_metric(c, m, [riv])[0]
    for r in riv:
        r.pop("vf")
    without = eng._eval_metric(c, m, [riv])[0]
    m_src = T.metric(eng, "r_src")
    assert abs(with_vf - m_src) <= 1e-5 and abs(without - m_src) > 1e-3
