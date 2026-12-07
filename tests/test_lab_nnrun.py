"""The forward core's building blocks (nnrun.Prog): events are issued in the model's execution order whatever order they were added in,
an event can stop the forward, a module the forward never calls is a clean refusal, and an ambient Prog switches prefix reuse off."""

import pytest
import torch

from interpctl import nnrun
from interpctl._util import MOCK_MODEL
from ._ctx import two_by_two


@pytest.fixture(scope="module")
def eng(tmp_path_factory):
    pytest.importorskip("nnsight")
    from interpctl.engine import Engine

    try:
        e = Engine(MOCK_MODEL, device="cpu", workdir=str(tmp_path_factory.mktemp("lab_nnrun")))
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")
    two_by_two(e, "a")
    return e


def _rows(eng):
    ids, mask = eng._pad([eng.ctx["a_TT"]["ids"]])
    return ids, mask


def test_events_run_in_execution_order_whatever_the_insertion_order(eng):
    seen = []
    prog = nnrun.Prog(eng)
    prog.on_output(eng.layers[3], lambda o: seen.append("L3"))  # added first, runs last
    prog.on_output(eng.layers[0], lambda o: seen.append("L0 out"))
    prog.on_input(eng._oproj(1), lambda z: seen.append("L1 o_proj in"))
    prog.on_output(eng._mix(1), lambda o: seen.append("L1 attn out"))
    prog.on_input(eng.layers[0], lambda x: seen.append("L0 in"))
    nnrun.forward(eng, prog, input_ids=_rows(eng)[0])
    assert seen == ["L0 in", "L0 out", "L1 o_proj in", "L1 attn out", "L3"]


def test_stop_ends_the_forward_early(eng):
    ran = []
    hk = eng.layers[3].register_forward_pre_hook(lambda m, a: ran.append(3))
    try:
        prog = nnrun.Prog(eng)
        prog.on_output(eng.layers[1], lambda o: nnrun.STOP)
        out = nnrun.forward(eng, prog, input_ids=_rows(eng)[0])
    finally:
        hk.remove()
    assert ran == [] and out is None  # layer 3 never ran; there is no output


def test_module_never_called_is_a_clean_refusal(eng):
    from interpctl.engine import LabError

    saved = eng._exec_order
    eng.__dict__["_exec_order"] = {k: v for k, v in saved.items() if ".mlp.down_proj" not in k}  # as fla's fused MLP: never entered
    try:
        assert nnrun.read_input(eng, eng._mlp(0).down_proj, input_ids=_rows(eng)[0]) is None
        with pytest.raises(LabError, match="never calls its down_proj"):
            eng.op_mlp_key(0, "The box on the table")
        with pytest.raises(nnrun.NeverCalled):
            nnrun.Prog(eng).on_output(eng._mlp(0).down_proj, lambda o: None)
    finally:
        eng.__dict__["_exec_order"] = saved


def test_ambient_prog_turns_prefix_reuse_off(eng):
    assert eng._plain_forward() is True
    with eng._ambient_prog(lambda prog: None):
        assert eng._plain_forward() is False
    assert eng._plain_forward() is True


def test_no_hooks_left_after_traces(eng):
    n0 = sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in eng.hf.modules())
    eng._forward([eng.ctx["a_TT"]["ids"]], [[{"kind": "zero", "site": "head", "layer": 1, "head": 0, "pos_t": torch.tensor([3])}]],
                 {"resid": [0, 2], "head": [1]})
    assert sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in eng.hf.modules()) == n0
