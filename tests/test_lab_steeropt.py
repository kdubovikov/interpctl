"""dir_optimize and dir_show on the random tiny Qwen3 (CPU, fp32)."""

import numpy as np
import pytest
import torch

from interpctl._util import MOCK_MODEL

TEXTS = ["The meeting is at noon. Is the room free? Answer:", "A short one. Answer:", "Another text that is somewhat longer. Question: done? Answer:",
         "Tiny. Answer:", "Yet another sentence of medium length goes here. Answer:", "The last plain text, with a few more words in it. Answer:"]
GROUPS = ["g0", "g0", "g1", "g1", "g2", "g2"]
YN = {"suffix": " Final", "a": " Yes", "b": " No"}


@pytest.fixture(scope="module")
def eng(tmp_path_factory):
    pytest.importorskip("transformers")
    from interpctl.engine import Engine

    try:
        e = Engine(MOCK_MODEL, device="cpu", workdir=str(tmp_path_factory.mktemp("lab_steeropt")))
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")
    e.op_dataset_add("plain", items=[{"text": t, "group": g, "id": f"p{i}"} for i, (t, g) in enumerate(zip(TEXTS, GROUPS))], metric=YN)
    return e


def test_max_and_min_move_metric_and_norm_is_exact(eng):
    r = eng.op_dir_optimize("up", "plain", layer=1, goal="max", steps=15, norm=5.0, seed=1)
    assert abs(r["norm"] - 5.0) < 1e-4 and abs(float(eng.dirs["up"]["vec"].norm()) - 5.0) < 1e-4
    assert r["train"]["shift"] > r["train"]["random_shift"] and r["train"]["shift"] > 0
    assert r["loss"]["improved"] and r["verify"] == "edit_eval"
    assert r["n_train"] + r["n_heldout"] == 6 and r["n_heldout"] == 2
    d = eng.op_dir_optimize("down", "plain", layer=1, goal="min", steps=15, norm=5.0, seed=1)
    assert d["train"]["shift"] < 0 < r["train"]["shift"]


def test_saved_dir_reproduces_shift_via_dataset_eval(eng):
    r = eng.op_dir_optimize("v1", "plain", layer=1, steps=10, norm=4.0)
    base = eng.op_dataset_eval("plain")["mean"]
    iv = [{"kind": "steer", "dir": "v1", "layer": 1, "pos": "all", "alpha": 4.0}]
    steered = eng.op_dataset_eval("plain", ivs=iv)["mean"]
    tr, he = r["train"], r["heldout"]
    expect = (tr["shift"] * tr["n"] + he["shift"] * he["n"]) / (tr["n"] + he["n"])
    assert abs((steered - base) - expect) < 1e-3


def test_split_by_group_deterministic_and_random_control(eng):
    a = eng.op_dir_optimize("s1", "plain", layer=2, steps=3, norm=3.0, seed=7)
    b = eng.op_dir_optimize("s2", "plain", layer=2, steps=3, norm=3.0, seed=7)
    assert a["heldout_groups"] == b["heldout_groups"] and len(a["heldout_groups"]) == 1
    assert torch.allclose(eng.dirs["s1"]["vec"], eng.dirs["s2"]["vec"])
    assert a["heldout"]["random_shift"] == b["heldout"]["random_shift"]
    assert set(eng.dirs["s1"]["train_groups"]) | set(a["heldout_groups"]) == set(GROUPS)
    assert not set(eng.dirs["s1"]["train_groups"]) & set(a["heldout_groups"])


def test_probe_metric_and_errors(eng):
    from interpctl.engine import LabError

    eng.op_dir_save("pr", torch.randn(eng.d, generator=torch.Generator().manual_seed(2)).tolist())
    r = eng.op_dir_optimize("pv", "plain", layer=1, metric={"probe": "pr", "layer": 2}, steps=8, norm=3.0)
    assert r["train"]["shift"] > 0
    with pytest.raises(LabError):
        eng.op_dir_optimize("x", "plain", layer=3, metric={"probe": "pr", "layer": 1}, steps=1, norm=1.0)
    with pytest.raises(LabError):
        eng.op_dir_optimize("x", "plain", layer=1, goal="sideways")
    with pytest.raises(LabError):
        eng.op_dir_optimize("x", "nope", layer=1)
    eng.op_dataset_add("one", items=[{"text": t, "group": "g"} for t in TEXTS[:2]], metric=YN)
    with pytest.raises(LabError):
        eng.op_dir_optimize("x", "one", layer=1)
    eng.op_dataset_add("rep", items=[{"text": "a b a b a b a b", "group": "g1"}, {"text": "c d c d c d c d", "group": "g2"}], metric={"n": 2})
    with pytest.raises(LabError):
        eng.op_dir_optimize("x", "rep", layer=1)


def test_dir_show_and_old_entries_default_to_dir(eng):
    from interpctl.engine import LabError

    eng.op_dir_save("old", [0.5] * eng.d)  # no kind key, as entries saved before v6
    s = eng.call("dir_show", {"name": "old"})
    assert s["kind"] == "dir" and "values" not in str(s["vec"])
    assert len(eng.call("dir_show", {"name": "old", "vector": True})["vec"]["values"]) == eng.d
    eng.op_dir_optimize("shown", "plain", layer=1, steps=1, norm=2.0)
    s = eng.call("dir_show", {"name": "shown"})
    assert s["kind"] == "dir" and s["layer"] == 1 and "dir_optimize" in s["how"]
    with pytest.raises(LabError):
        eng.op_dir_show("missing")
    json_ok = eng.call("dir_optimize", {"name": "viacall", "dataset": "plain", "layer": 1, "steps": 2, "norm": 2.0})
    assert json_ok["kind"] == "dir"
    assert np.isfinite(json_ok["train"]["shift"])
