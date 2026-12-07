"""v3 integration on the random tiny Qwen3 (CPU, fp32): the three features registered on one Engine, one exported edit
directory read by both edit_export_lora and edit_ivs, and metric_add names usable with delta ivs in `run`."""

import pytest
import torch

from interpctl._util import MOCK_MODEL
from ._ctx import two_by_two

O2 = "model.layers.2.self_attn.o_proj.weight"


@pytest.fixture(scope="module")
def eng(tmp_path_factory):
    pytest.importorskip("transformers")
    pytest.importorskip("nnsight")
    from interpctl.engine import Engine

    try:
        e = Engine(MOCK_MODEL, device="cpu", workdir=str(tmp_path_factory.mktemp("lab_v3")))
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")
    two_by_two(e, "a")
    e.op_dir_save("rd", torch.randn(e.d, generator=torch.Generator().manual_seed(1)).tolist())
    return e


def test_ops_registered_once_and_in_help(eng):
    h = eng.ops_help()
    for op in ("dataset_add", "dataset_from_contexts", "dataset_show", "dataset_drop", "dataset_eval", "metric_add",
               "metric_show", "edit_eval", "edit_export_lora", "edit_ivs"):
        assert op in h and h[op].strip()


def test_one_export_dir_feeds_lora_and_delta_ivs(eng, tmp_path):
    from interpctl.engine import LabError

    eng.op_metric_add("yn", {"a": " Yes", "b": " No"})
    eng.op_edit_begin("t")
    eng.op_edit_apply("t", "project_out", O2, head=1, dir="rd", side="out")
    eng.op_edit_apply("t", "scale", "down_proj", layer=1, rows=[3, 5], factor=0.5)
    m = eng._metric(eng._get_ctx("a_TT"), "yn")
    assert m == {"suffix": "", "a": " Yes", "b": " No"}
    w = eng._eval_metric(eng._get_ctx("a_TT"), m, [[]])[0]
    eng.op_edit_export("t", str(tmp_path / "ex"))
    eng.op_edit_rollback("t")

    lo = eng.op_edit_export_lora(str(tmp_path / "lora"), src=str(tmp_path / "ex"), rank=64)
    assert lo["verify"]["reproduced"]
    ivs = eng.op_edit_ivs(src=str(tmp_path / "ex"))["ivs"]
    out = eng.op_run("a_TT", metric="yn", ivs=ivs)
    assert abs(out["metric_intervened"] - w) < 1e-4
    assert abs(out["metric"] - w) > 1e-6

    eng.op_metric_add("yn_set", {"a": [" Yes", " yes"], "b": [" No", " no"]})
    with pytest.raises(LabError):
        eng._metric(eng._get_ctx("a_TT"), "yn_set")
