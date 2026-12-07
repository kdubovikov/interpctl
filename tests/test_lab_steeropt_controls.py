"""Checks for dir_optimize and dir_show (CPU, MOCK_MODEL)."""

import json

import numpy as np
import pytest
import torch

from interpctl._util import MOCK_MODEL

TEXTS = ["The meeting is at noon. Is the room free? Answer:", "A short one. Answer:", "Another text that is somewhat longer. Question: done? Answer:",
         "Tiny. Answer:", "Yet another sentence of medium length goes here. Answer:", "The last plain text, with a few more words in it. Answer:",
         "One more line for the fourth group. Answer:", "And the final item here. Answer:"]
GROUPS = ["g0", "g0", "g1", "g1", "g2", "g2", "g3", "g3"]
YN = {"suffix": " Final", "a": " Yes", "b": " No"}
MULTI = {"suffix": " Final", "a": [" Yes", " absolutely certain"], "b": [" No", " not at all"], "pool": "logsumexp"}
MULTI_MAX = {**MULTI, "pool": "max"}


@pytest.fixture(scope="module")
def eng(tmp_path_factory):
    pytest.importorskip("transformers")
    from interpctl.engine import Engine

    try:
        e = Engine(MOCK_MODEL, device="cpu", workdir=str(tmp_path_factory.mktemp("lab_steeropt_rev")))
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")
    e.op_dataset_add("rv", items=[{"text": t, "group": g} for t, g in zip(TEXTS, GROUPS)], metric=YN)
    return e


def _exact(eng, vec, layer, pos, metric=None, ds="rv"):
    iv = [{"kind": "steer", "dir": vec.tolist(), "layer": layer, "pos": pos, "unit": False}]
    return eng._ds_values(ds, metric, iv)[0]


def _train_idx(eng, r, ds="rv"):
    held = set(r["heldout_groups"])
    return [k for k, it in enumerate(eng._ds(ds)["items"]) if it["group"] not in held]


@pytest.mark.parametrize("metric", [None, MULTI, MULTI_MAX])
def test_differentiable_objective_matches_exact_dataset_path(eng, metric):
    """loss.final (the op's differentiable objective at the learned v) equals the exact _ds_values mean on train items."""
    r = eng.op_dir_optimize("obj", "rv", layer=1, metric=metric, steps=4, norm=3.0, seed=3)
    tr = _train_idx(eng, r)
    vals = _exact(eng, eng.dirs["obj"]["vec"], 1, "all", metric)
    assert abs(float(np.mean([vals[k] for k in tr])) - r["loss"]["final"]) < 1e-3
    assert abs(r["train"]["steered"] - r["loss"]["final"]) < 1e-3
    base = eng._ds_values("rv", metric, None)[0]
    assert abs(r["train"]["base"] - float(np.mean([base[k] for k in tr]))) < 1e-6


def test_random_control_is_seeded_equal_norm_direction(eng):
    r = eng.op_dir_optimize("rc", "rv", layer=2, steps=2, norm=6.0, seed=11)
    g = torch.Generator().manual_seed(11)
    u = torch.randn(eng.d, generator=g)
    rnd = u / u.norm() * 6.0
    vals, base = _exact(eng, rnd, 2, "all"), eng._ds_values("rv", None, None)[0]
    held = set(r["heldout_groups"])
    te = [k for k, it in enumerate(eng._ds("rv")["items"]) if it["group"] in held]
    assert abs(float(np.mean([vals[k] - base[k] for k in te])) - r["heldout"]["random_shift"]) < 1e-4


def test_default_norm_and_lr(eng):
    r = eng.op_dir_optimize("dn", "rv", layer=2, steps=1, pos="decision")
    tr = _train_idx(eng, r)
    items = eng._ds("rv")["items"]
    ns = []
    for k in tr:
        c = eng._ds_ctx(items[k])
        _, got = eng._forward([c["ids"]], [[]], capture={"resid": [2]}, lp_pos=[[]])
        ns.append(float(got["resid"][2][0, eng._pos(c, "decision")].norm(dim=-1).mean()))
    assert abs(r["norm"] - float(np.mean(ns))) < 1e-3 * float(np.mean(ns))
    assert abs(r["lr"] - r["norm"] / 20) < 1e-6


def test_start_is_first_order_best_direction(eng):
    """steps=0 keeps the gradient start; its directional derivative (finite differences on the exact path) beats random ones."""
    r = eng.op_dir_optimize("g0", "rv", layer=1, steps=0, norm=1.0, seed=0)
    tr = _train_idx(eng, r)
    eps = 1e-2

    def dd(u):
        u = u / u.norm()
        p, m = _exact(eng, eps * u, 1, "all"), _exact(eng, -eps * u, 1, "all")
        return float(np.mean([(p[k] - m[k]) / (2 * eps) for k in tr]))
    d0 = dd(eng.dirs["g0"]["vec"].clone())
    gen = torch.Generator().manual_seed(5)
    assert d0 > 0
    assert all(d0 > abs(dd(torch.randn(eng.d, generator=gen))) for _ in range(4))
    rmin = eng.op_dir_optimize("g0m", "rv", layer=1, steps=0, norm=1.0, seed=0, goal="min")
    assert torch.allclose(eng.dirs["g0m"]["vec"], -eng.dirs["g0"]["vec"], atol=1e-5)
    assert rmin["loss"]["improved"] is False


def test_probe_same_layer_converges_to_probe_direction(eng):
    """Probe at the steered layer: metric = h.p_hat, so the optimum of ||v|| = n is v = n p_hat and shift = n exactly."""
    p = torch.randn(eng.d, generator=torch.Generator().manual_seed(9))
    eng.op_dir_save("rp", p.tolist())
    r = eng.op_dir_optimize("pp", "rv", layer=2, metric={"probe": "rp", "layer": 2, "pos": "decision"}, steps=5, norm=2.5)
    v = eng.dirs["pp"]["vec"]
    assert float(v @ p / (v.norm() * p.norm())) > 0.999
    assert abs(r["train"]["shift"] - 2.5) < 1e-3 and abs(r["heldout"]["shift"] - 2.5) < 1e-3
    assert abs(r["heldout"]["random_shift"]) < 2.5


def test_pos_decision_only_touches_decision(eng):
    r = eng.op_dir_optimize("pd", "rv", layer=1, pos="decision", steps=3, norm=4.0)
    assert eng.dirs["pd"]["pos"] == "decision"
    vals = _exact(eng, eng.dirs["pd"]["vec"], 1, "decision")
    base = eng._ds_values("rv", None, None)[0]
    tr = _train_idx(eng, r)
    assert abs(float(np.mean([vals[k] - base[k] for k in tr])) - r["train"]["shift"]) < 1e-4


def test_no_side_effects_and_no_leaked_hooks(eng):
    from interpctl.engine import LabError

    eng.op_dir_save("keep", [0.1] * eng.d)
    before = eng._ds_values("rv", None, None)[0]
    keep = eng.dirs["keep"]["vec"].clone()
    eng.op_dir_save("rp2", torch.randn(eng.d).tolist())
    for bad in [dict(layer=3, metric={"probe": "rp2", "layer": 1}), dict(layer=99), dict(layer=1, goal="up"),
                dict(layer=1, norm=-1.0), dict(layer=1, metric={"n": 2})]:
        with pytest.raises(LabError):
            eng.op_dir_optimize("bad", "rv", steps=1, **bad)
    assert "bad" not in eng.dirs
    eng.op_dir_optimize("se", "rv", layer=1, steps=2, norm=2.0)
    after = eng._ds_values("rv", None, None)[0]
    assert before == after  # bit-identical: no hooks left behind
    assert torch.equal(eng.dirs["keep"]["vec"], keep)
    assert all(not p.requires_grad and p.grad is None for p in eng.hf.parameters())
    for m in eng.hf.modules():
        assert not m._forward_hooks or all("steer" not in getattr(h, "__name__", "") and "grab" not in getattr(h, "__name__", "")
                                           for h in m._forward_hooks.values())


def test_heldout_fraction_and_seed_split(eng):
    r = eng.op_dir_optimize("hf", "rv", layer=1, steps=1, norm=1.0, heldout=0.5, seed=4)
    assert len(r["heldout_groups"]) == 2 and r["n_heldout"] == 4 and r["n_train"] == 4
    r1 = eng.op_dir_optimize("hf1", "rv", layer=1, steps=1, norm=1.0, heldout=0.99, seed=4)
    assert len(r1["heldout_groups"]) == 3  # always one group left for training
    r0 = eng.op_dir_optimize("hf0", "rv", layer=1, steps=1, norm=1.0, heldout=0.0, seed=4)
    assert len(r0["heldout_groups"]) == 1


def test_shared_rules_entry_and_result(eng):
    r = eng.op_dir_optimize("sr", "rv", layer=1, metric=MULTI, steps=2, norm=2.0)
    e = eng.dirs["sr"]
    assert e["kind"] == "dir" and isinstance(e["how"], str)
    assert "dir_optimize" in e["how"] and "layer=1" in e["how"] and "rv" in e["how"]
    assert r["verify"] == "edit_eval"
    for blk in ("train", "heldout"):
        assert set(r[blk]) >= {"base", "steered", "shift", "random_shift", "n"}
    assert isinstance(r["beats_random_heldout"], bool)
    doc = eng.ops_help()["dir_optimize"]
    assert "das" in doc and "name" in doc and "verify" in doc.lower() or "edit_eval" in doc
    import inspect
    sig = inspect.signature(eng.op_dir_optimize).parameters
    assert {"name", "dataset", "metric", "layer", "pos", "goal", "steps", "lr", "norm", "seed"} <= set(sig)
    # usable as an ordinary direction elsewhere
    assert "cos" in eng.op_dir_cos("sr", "sr")
    json.dumps(eng.call("dir_show", {"name": "sr"}))


def test_entry_records_metric(eng):
    """Shared rules: `how` names the inputs; the objective metric is an input and must be recoverable from the entry."""
    eng.op_dir_optimize("mr", "rv", layer=1, metric=MULTI, steps=1, norm=2.0)
    s = eng.op_dir_show("mr")
    assert "absolutely certain" in json.dumps(s, default=str)


def test_dir_show_tensor_fields_and_no_raw_values(eng):
    eng.dirs["fake_eraser"] = {"kind": "eraser", "vec": torch.ones(eng.d), "mean": torch.zeros(eng.d), "L": torch.eye(eng.d)[:, :1],
                               "R": torch.eye(eng.d)[:, :1], "rank": 1, "how": "test"}
    s = eng.call("dir_show", {"name": "fake_eraser"})
    assert s["kind"] == "eraser" and s["L"]["shape"] == [eng.d, 1] and s["rank"] == 1
    txt = json.dumps(s)
    assert "values" not in txt
    sv = eng.call("dir_show", {"name": "fake_eraser", "vector": True})
    assert len(sv["L"]["values"]) == eng.d and len(sv["vec"]["values"]) == eng.d
    eng.op_dir_diffmeans("dm", [eng._ds("rv")["items"][0]["ctx"]], [eng._ds("rv")["items"][1]["ctx"]], layer=1)
    s = eng.op_dir_show("dm")
    assert s["kind"] == "dir" and s["how"] == "diffmeans" and "kind" not in eng.dirs["dm"]  # default read, store untouched


@pytest.mark.parametrize("goal", ["max", "min"])
def test_huge_lr_never_returns_worse_than_start(eng, goal):
    """Fix round 1: with a destructive lr the op returns the best iterate; loss fields agree with the exact path."""
    r = eng.op_dir_optimize("hl", "rv", layer=1, goal=goal, steps=6, norm=4.0, lr=400.0, seed=2)
    s = 1.0 if goal == "max" else -1.0
    lo = r["loss"]
    assert set(lo) == {"first", "final", "improved"}
    assert s * lo["final"] >= s * lo["first"] - 1e-6
    assert lo["improved"] == bool(s * lo["final"] > s * lo["first"])
    tr = _train_idx(eng, r)
    vals = _exact(eng, eng.dirs["hl"]["vec"], 1, "all")
    assert abs(float(np.mean([vals[k] for k in tr])) - lo["final"]) < 1e-3
    # first is the value at the gradient start (steps=0 run returns that start)
    r0 = eng.op_dir_optimize("hl0", "rv", layer=1, goal=goal, steps=0, norm=4.0, seed=2)
    assert abs(r0["loss"]["first"] - lo["first"]) < 1e-4 and r0["loss"]["first"] == r0["loss"]["final"]
    assert abs(float(eng.dirs["hl"]["vec"].norm()) - 4.0) < 1e-4


def test_probe_later_layer_objective_matches_exact(eng):
    p = torch.randn(eng.d, generator=torch.Generator().manual_seed(21))
    eng.op_dir_save("rp3", p.tolist())
    m = {"probe": "rp3", "layer": 3, "pos": "decision"}
    r = eng.op_dir_optimize("pl", "rv", layer=1, metric=m, steps=4, norm=3.0)
    tr = _train_idx(eng, r)
    vals = _exact(eng, eng.dirs["pl"]["vec"], 1, "all", m)
    assert abs(float(np.mean([vals[k] for k in tr])) - r["loss"]["final"]) < 1e-3
    assert r["train"]["shift"] > r["train"]["random_shift"]


def test_probe_on_non_dir_entry_names_kind(eng):
    from interpctl.engine import LabError

    eng.dirs["sub_x"] = {"kind": "subspace", "vec": torch.ones(eng.d), "how": "test"}
    with pytest.raises(LabError, match="subspace"):
        eng.op_dir_optimize("bad2", "rv", layer=1, metric={"probe": "sub_x", "layer": 2}, steps=1, norm=1.0)
    assert "bad2" not in eng.dirs


def test_how_records_metric_compactly(eng):
    long = {"suffix": " Final", "a": [" Yes"] + [f" word{i}" for i in range(30)], "b": [" No"], "pool": "max"}
    eng.op_dir_optimize("hw", "rv", layer=1, metric=long, steps=1, norm=1.0)
    e = eng.dirs["hw"]
    assert "metric=" in e["how"] and e["how"].endswith("...")
    assert len(e["how"].split("metric=", 1)[1]) <= 160
    assert "word29" in json.dumps(e["metric"])  # full spec kept in its own field
    eng.op_dir_optimize("hw2", "rv", layer=1, steps=1, norm=1.0)
    assert "Yes" in eng.dirs["hw2"]["how"]  # default (dataset) metric recorded too


def test_named_metric_and_call_path(eng):
    eng.op_metric_add("yn_rev", YN)
    r = eng.call("dir_optimize", {"name": "nm", "dataset": "rv", "metric": "yn_rev", "layer": 2, "steps": 2, "norm": 2.0})
    json.dumps(r)
    tr = _train_idx(eng, r)
    vals = _exact(eng, eng.dirs["nm"]["vec"], 2, "all")
    assert abs(float(np.mean([vals[k] for k in tr])) - r["loss"]["final"]) < 1e-3
