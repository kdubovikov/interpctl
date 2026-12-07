"""Feature 5 (probe_train, das, subpatch) on the random tiny Qwen3 (CPU, fp32): exactness identities."""

import numpy as np
import pytest
import torch

from interpctl.ops_subspace import _auc, _group_folds
from interpctl._util import MOCK_MODEL
from ._ctx import two_by_two


@pytest.fixture(scope="module")
def eng(tmp_path_factory):
    pytest.importorskip("transformers")
    from interpctl.engine import Engine

    try:
        e = Engine(MOCK_MODEL, device="cpu", workdir=str(tmp_path_factory.mktemp("lab")))
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")
    with torch.no_grad():
        e.hf.model.norm.weight.mul_(40.0)  # random tiny model: make the logit differences between cells O(1)
    two_by_two(e, "a", bake=False)  # unbaked: readout has a suffix
    two_by_two(e, "b")  # question baked in
    two_by_two(e, "c", gap=2)
    two_by_two(e, "e", order="self_then_obs", gap=1)
    return e


def _forward_resid(eng, ctx, ivs, layer):
    c = eng._get_ctx(ctx)
    with torch.inference_mode():
        _, got = eng._forward([c["ids"]], [eng._resolve_ivs(c, ivs)], capture={"resid": [layer]}, lp_pos=[[]])
    return got["resid"][layer][0]


# ---------------------------------------------------------------- subpatch
def test_subpatch_full_basis_equals_patch(eng):
    eye = torch.eye(eng.d)
    for pos in ("decision", "obs", "question"):
        sub = {"kind": "subpatch", "src": "b_TT", "layer": 1, "pos": pos, "dirs": eye.tolist()}
        pat = {"kind": "patch", "site": "resid", "src": "b_TT", "layer": 1, "pos": pos}
        r1 = eng.call("run", {"ctx": "b_FT", "ivs": [sub]})
        r2 = eng.call("run", {"ctx": "b_FT", "ivs": [pat]})
        assert abs(r1["metric_intervened"] - r2["metric_intervened"]) < 1e-4
        assert abs(r1["metric_intervened"] - r1["metric"]) > 1e-3 or pos == "obs"
    # a rotated complete basis (not the standard one) is the same patch
    Q = torch.linalg.qr(torch.randn(eng.d, eng.d, generator=torch.Generator().manual_seed(1))).Q
    r3 = eng.call("run", {"ctx": "b_FT", "ivs": [{"kind": "subpatch", "src": "b_TT", "layer": 1, "pos": "decision",
                                                  "dirs": Q.T.tolist()}]})
    r2 = eng.call("run", {"ctx": "b_FT", "ivs": [{"kind": "patch", "site": "resid", "src": "b_TT", "layer": 1}]})
    # metrics are rounded to 4 decimals, so a rotated basis may land one unit away in the last digit
    assert abs(r3["metric_intervened"] - r2["metric_intervened"]) < 2e-4


def test_subpatch_swaps_only_the_subspace(eng):
    g = torch.Generator().manual_seed(2)
    M = torch.randn(eng.d, 3, generator=g)
    Q = torch.linalg.qr(M).Q
    dst, src, l = "b_FT", "b_TT", 1
    iv = {"kind": "subpatch", "src": src, "layer": l, "pos": "decision", "dirs": [M[:, 0], M[:, 1], M[:, 2], M[:, 0] + M[:, 1]]}  # dependent dir
    new = _forward_resid(eng, dst, [iv], l)[-1]
    h_dst, h_src = _forward_resid(eng, dst, [], l)[-1], _forward_resid(eng, src, [], l)[-1]
    assert torch.allclose(Q.T @ new, Q.T @ h_src, atol=1e-4)
    P = torch.eye(eng.d) - Q @ Q.T
    assert torch.allclose(P @ new, P @ h_dst, atol=1e-4)
    # other positions untouched
    assert torch.allclose(_forward_resid(eng, dst, [iv], l)[:-1], _forward_resid(eng, dst, [], l)[:-1], atol=1e-6)
    # dir names work, single name works, and a non-resid site is refused
    eng.call("dir_save", {"name": "sp_u", "vector": M[:, 0].tolist()})
    a = eng.call("run", {"ctx": dst, "ivs": [{"kind": "subpatch", "src": src, "layer": l, "dirs": "sp_u"}]})
    b = eng.call("run", {"ctx": dst, "ivs": [{"kind": "subpatch", "src": src, "layer": l, "dirs": ["sp_u"]}]})
    assert a["metric_intervened"] == b["metric_intervened"]
    with pytest.raises(Exception):
        eng.call("run", {"ctx": dst, "ivs": [{"kind": "subpatch", "src": src, "layer": l, "dirs": "sp_u", "site": "attn"}]})


# ---------------------------------------------------------------- DAS training path == engine path
@pytest.mark.parametrize("ctxs,pos,metric", [
    (("b_TT", "b_FT"), "decision", None),
    (("b_TT", "b_FT"), "question", None),
    (("a_TT", "a_FT"), "decision", None),  # unbaked: suffix tokens, two-row path
    (("b_TT", "b_FT"), "decision", {"probe": "sp_probe", "layer": 3}),
    (("b_TT", "b_FT"), "decision", {"probe": "sp_probe", "layer": 3, "pos": "obs"}),  # probed positions precede the interchange
    (("b_TT", "b_FT"), "question", {"probe": "sp_probe", "layer": 1, "pos": "all"}),  # probe at the intervention layer
    (("c_TT", "e_FT"), "decision", None),  # different lengths, end-aligned
])
def test_plan_values_match_engine(eng, ctxs, pos, metric):
    eng.call("dir_diffmeans", {"name": "sp_probe", "pos_ctxs": ["a_TT"], "neg_ctxs": ["a_FT"], "layer": 3})
    s, d = ctxs
    cs, cd = eng._get_ctx(s), eng._get_ctx(d)
    m = eng._metric(cd, metric)
    Q = torch.linalg.qr(torch.randn(eng.d, 3, generator=torch.Generator().manual_seed(3))).Q
    plan = eng._das_plan(cd, cs, m, 1, pos)
    with torch.inference_mode():
        got = float(eng._plan_values([plan], 1, Q)[0])
        want = eng._eval_metric(cd, m, [eng._resolve_ivs(cd, [{"kind": "subpatch", "src": s, "layer": 1, "pos": pos, "dirs": [Q[:, i] for i in range(3)]}])])[0]
        # Q = 0-dim-equivalent: a zero-column basis is the clean metric
        clean = float(eng._plan_values([plan], 1, torch.zeros(eng.d, 1))[0])
        assert abs(clean - eng._eval_metric(cd, m, [[]])[0]) < 1e-4
        # batching several plans (different lengths) does not change any of them
        p2 = eng._das_plan(eng._get_ctx("c_FT"), eng._get_ctx("c_TT"), eng._metric(eng._get_ctx("c_FT"), None), 1, "decision")
        both = eng._plan_values([plan, p2], 1, Q)
        assert abs(float(both[0]) - got) < 1e-4 and abs(float(both[1]) - float(eng._plan_values([p2], 1, Q)[0])) < 1e-4
    assert abs(got - want) < 1e-4


# ---------------------------------------------------------------- DAS
def test_das_full_dim_equals_patch(eng):
    r = eng.call("das", {"name": "sp_full", "pairs": [["b_TT", "b_FT"], ["b_FF", "b_TF"]], "layer": 1, "dim": eng.d, "steps": 3,
                         "test_pairs": [["b_TF", "b_FF"]], "n_random": 1})
    assert abs(r["train"]["das"] - r["train"]["full_patch"]) < 1e-3
    assert abs(r["test"]["das"] - r["test"]["full_patch"]) < 1e-3
    assert abs(r["test"]["random"] - r["test"]["full_patch"]) < 1e-3  # a random complete basis is also the full patch
    assert r["dirs"] == [f"sp_full_{i}" for i in range(eng.d)]
    # patch_sweep (the engine's own patch recovery) agrees with the reported full-patch recovery
    ps = eng.call("patch_sweep", {"src": "b_TT", "dst": "b_FT", "layers": [1], "pos": ["decision"]})["recovery"][0][0]
    r1 = eng.call("das", {"name": "sp_full1", "pairs": [["b_TT", "b_FT"]], "layer": 1, "dim": eng.d, "steps": 1, "n_random": 0})
    assert abs(r1["train"]["das"] - ps) < 1e-3 and abs(r1["train"]["full_patch"] - ps) < 1e-3


def test_das_learns_and_saves_orthonormal_dirs(eng):
    pairs = [["b_TT", "b_FT"], ["b_TF", "b_FF"], ["c_TT", "c_FT"]]
    r = eng.call("das", {"name": "sp_d", "pairs": pairs, "layer": 1, "dim": 2, "steps": 60, "lr": 0.05, "test_pairs": [["e_TT", "e_FT"]],
                         "n_random": 3})
    assert r["loss_curve"][-1][1] < 0.7 * r["loss_curve"][0][1]
    assert r["train"]["das"] > r["train"]["random"] + 0.1
    assert r["test"] is not None and len(r["test"]["per_pair"]) == 1
    Q = torch.stack([eng.dirs[f"sp_d_{i}"]["vec"] for i in range(2)], 1)
    assert torch.allclose(Q.T @ Q, torch.eye(2), atol=1e-4)
    # the saved directions reproduce the reported train recovery through a plain subpatch iv
    rec = []
    for s, d in pairs:
        o = eng.call("run", {"ctx": d, "ivs": [{"kind": "subpatch", "src": s, "layer": 1, "dirs": ["sp_d_0", "sp_d_1"]}]})
        ms = eng.call("run", {"ctx": s})["metric"]
        rec.append((o["metric_intervened"] - o["metric"]) / (ms - o["metric"]))
    assert abs(np.mean(rec) - r["train"]["das"]) < 1e-3


def test_das_fast_eval_matches_exact(eng):
    kw = {"pairs": [["b_TT", "b_FT"]], "layer": 1, "dim": 2, "steps": 5, "test_pairs": [["c_TT", "c_FT"], ["c_TF", "c_FF"]], "n_random": 2}
    a = eng.call("das", {"name": "sp_e", **kw})
    b = eng.call("das", {"name": "sp_e", **kw, "exact": False})
    for part in ("train", "test"):
        for k in ("das", "diffmeans", "random", "full_patch"):
            assert abs(a[part][k] - b[part][k]) < 1e-3, (part, k)


def test_das_errors(eng):
    with pytest.raises(Exception):
        eng.call("das", {"name": "x", "pairs": [], "layer": 1})
    with pytest.raises(Exception):  # probe metric below the intervention layer
        eng.call("das", {"name": "x", "pairs": [["b_TT", "b_FT"]], "layer": 2, "metric": {"probe": "sp_probe", "layer": 1}})


# ---------------------------------------------------------------- probes
def _plant(eng, n_per_class=8, T=3, layer=2, noise=0.5, seed=0):
    g = torch.Generator().manual_seed(seed)
    u = torch.randn(eng.d, generator=g)
    u /= u.norm()
    pos, neg = [], []
    for i in range(2 * n_per_class):
        name = f"pl{i}"
        eng.call("ctx_add", {"name": name, "text": "one two three"})
        T_ = len(eng.ctx[name]["ids"])
        sign = 1.0 if i < n_per_class else -1.0
        eng.cache[(name, "resid", layer)] = sign * 2.0 * u[None] + noise * torch.randn(T_, eng.d, generator=g)
        (pos if sign > 0 else neg).append(name)
    return u, pos, neg


def test_probe_planted_separable(eng):
    u, pos, neg = _plant(eng)
    r = eng.call("probe_train", {"name": "sp_pl", "pos_ctxs": pos, "neg_ctxs": neg, "layer": 2, "pos": "all", "cv": 4})
    assert r["heldout_acc"] > 0.99 and r["heldout_auc"] > 0.99 and r["train_acc"] > 0.99
    assert abs(r["gap"]) < 0.02
    assert r["cos_diffmeans"] > 0.9
    assert float(eng.dirs["sp_pl"]["vec"] @ u / eng.dirs["sp_pl"]["vec"].norm()) > 0.9
    assert r["chance_acc"] < 0.75  # shuffled context labels are not decodable on held-out contexts
    assert r["n"]["samples"] == 16 * len(eng.ctx["pl0"]["ids"]) and r["n"]["d"] == eng.d
    # the saved direction works as a probe metric: separates classes
    m = {"probe": "sp_pl", "layer": 2, "pos": "decision"}
    # (probe metric reads live residuals, not the planted cache; just check it is accepted)
    assert "metric" in eng.call("run", {"ctx": pos[0], "metric": m})


def test_probe_noise_only_is_chance(eng):
    _, pos, neg = _plant(eng, noise=0.5)
    for i, n in enumerate(pos + neg):  # destroy the planted signal: pure noise with the same labels
        eng.cache[(n, "resid", 2)] = torch.randn(len(eng.ctx[n]["ids"]), eng.d, generator=torch.Generator().manual_seed(i))
    r = eng.call("probe_train", {"name": "sp_pn", "pos_ctxs": pos, "neg_ctxs": neg, "layer": 2, "pos": "decision", "cv": 4})
    assert r["train_acc"] > 0.99 and r["final_train_acc"] > 0.99  # d >> n: any labels are separable in training
    assert r["heldout_acc"] < 0.8 and r["gap"] > 0.2  # ...but not held out: the gap exposes it


def test_probe_folds_never_share_a_context(eng):
    _, pos, neg = _plant(eng, n_per_class=7)
    r = eng.call("probe_train", {"name": "sp_pf", "pos_ctxs": pos, "neg_ctxs": neg, "layer": 2, "pos": "all", "cv": 5})
    folds = r["folds"]
    assert len(folds) == 5
    flat = [n for f in folds for n in f]
    assert sorted(flat) == sorted(pos + neg)  # each context is held out exactly once, never split across folds
    assert all(any(n in pos for n in f) and any(n in neg for n in f) for f in folds)  # both classes in every fold
    # the helper itself, for several seeds and sizes
    for seed in range(5):
        for npos, nneg, cv in [(5, 5, 5), (9, 4, 4), (3, 8, 3)]:
            fl = _group_folds([f"p{i}" for i in range(npos)], [f"n{i}" for i in range(nneg)], cv, seed)
            allc = [n for f in fl for n in f]
            assert len(allc) == len(set(allc)) == npos + nneg
            assert all(any(n.startswith("p") for n in f) and any(n.startswith("n") for n in f) for f in fl)
    # cv is reduced when a class has few contexts; fewer than 2 is an error
    r = eng.call("probe_train", {"name": "sp_pf2", "pos_ctxs": pos[:3], "neg_ctxs": neg, "layer": 2, "pos": "decision", "cv": 5})
    assert r["cv"] == 3
    with pytest.raises(Exception):
        eng.call("probe_train", {"name": "sp_pf3", "pos_ctxs": pos[:1], "neg_ctxs": neg, "layer": 2})


def test_probe_grouped_folds(eng):
    _, pos, neg = _plant(eng, n_per_class=6)
    groups = {n: f"g{i % 6}" for i, n in enumerate(pos)} | {n: f"g{i % 6}" for i, n in enumerate(neg)}  # each group: one pos + one neg ctx
    r = eng.call("probe_train", {"name": "sp_pg", "pos_ctxs": pos, "neg_ctxs": neg, "layer": 2, "pos": "decision", "cv": 3, "groups": groups})
    assert r["cv"] == 3 and r["grouped"]
    for f in r["folds"]:
        assert {groups[n] for n in f} == {g for g in groups.values() if any(groups[n] == g for n in f)}
        assert all(groups[n] not in {groups[m] for m in sum((x for x in r["folds"] if x is not f), [])} for n in f)
    assert r["heldout_acc"] > 0.99
    r = eng.call("probe_train", {"name": "sp_pg2", "pos_ctxs": ["b_TT", "c_TT"], "neg_ctxs": ["b_FT", "c_FT"], "layer": 2, "pos": "obs",
                                 "groups": "prefix", "cv": 5})
    assert r["cv"] == 2 and all(len(f) == 2 for f in r["folds"])  # two prefixes -> two folds; a prefix is never split


def test_probe_on_two_by_two_cells(eng):
    r = eng.call("probe_train", {"name": "sp_cells", "pos_ctxs": ["b_TT", "b_TF", "c_TT", "c_TF"], "neg_ctxs": ["b_FT", "b_FF", "c_FT", "c_FF"],
                                 "layer": 2, "pos": "obs", "sample_pos": 4, "cv": 2})
    assert r["n"]["samples"] == 8 * 4 and 0.0 <= r["heldout_acc"] <= 1.0 and "sp_cells" in eng.dirs


def test_auc_helper():
    assert _auc(np.array([0.1, 0.2, 0.8, 0.9]), np.array([0, 0, 1, 1])) == 1.0
    assert _auc(np.array([0.9, 0.8, 0.2, 0.1]), np.array([0, 0, 1, 1])) == 0.0
    assert _auc(np.array([0.5, 0.5, 0.5, 0.5]), np.array([0, 1, 0, 1])) == 0.5
    assert np.isnan(_auc(np.array([1.0, 2.0]), np.array([1, 1])))
