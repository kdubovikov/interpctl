"""Checks for eraser_fit / ablate mode=leace on MOCK_MODEL, CPU."""
import json

import pytest
import torch

from interpctl._util import MOCK_MODEL
from ._ctx import two_by_two


@pytest.fixture(scope="module")
def eng(tmp_path_factory):
    pytest.importorskip("transformers")
    from interpctl.engine import Engine

    try:
        e = Engine(MOCK_MODEL, device="cpu", workdir=str(tmp_path_factory.mktemp("lab_erase_rev")))
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")
    two_by_two(e, "r", bake=False)
    return e


def _synth(n=4000, d=12, seed=0):
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(d, d, generator=g, dtype=torch.float64)
    y = (torch.rand(n, generator=g) < 0.4).double()
    u = torch.randn(d, generator=g, dtype=torch.float64)
    X = torch.randn(n, d, generator=g, dtype=torch.float64) @ A + y[:, None] * u + 3.0
    return X, y


def _ref_leace(X, y):
    """LEACE from the paper (Belrose et al. 2023, Thm 3.1): r(x) = x - W^+ P_{W Sxz} W (x - mu), W = Sxx^{-1/2} (ZCA)."""
    mu = X.mean(0)
    Xc = X - mu
    S = Xc.T @ Xc / len(X)
    Sxz = (Xc * (y - y.mean())[:, None]).mean(0)[:, None]
    ev, V = torch.linalg.eigh(S)
    W = V @ torch.diag(ev.rsqrt()) @ V.T
    Wp = V @ torch.diag(ev.sqrt()) @ V.T
    Q, _ = torch.linalg.qr(W @ Sxz)
    P = Q @ Q.T
    M = Wp @ P @ W
    return lambda Z: Z - (Z - mu) @ M.T


def test_fit_matches_reference_leace():
    from interpctl.ops_erase import EraseOps, leace_apply

    X, y = _synth()
    e = EraseOps._leace_fit(X, y, 1e-12)
    ref = _ref_leace(X, y)
    got = leace_apply(X, e).double()
    assert float((got - ref(X)).abs().max()) < 1e-3 * float(X.abs().max())


def test_covariance_zero_for_any_ridge_and_cheaper_than_orthogonal():
    from interpctl.ops_erase import EraseOps, leace_apply

    X, y = _synth(seed=1)
    for ridge in (1e-6, 1e-1, 10.0):
        Xe = leace_apply(X, EraseOps._leace_fit(X, y, ridge)).double()
        cov = ((Xe - Xe.mean(0)) * (y - y.mean())[:, None]).mean(0)
        assert float(cov.abs().max()) < 1e-4
    # least-squares optimality: LEACE moves points less (in expectation) than orthogonal projection onto delta-perp,
    # which also zeroes the cross-covariance
    e = EraseOps._leace_fit(X, y, 1e-9)
    Xe = leace_apply(X, e).double()
    d = e["delta"].double() / e["delta"].double().norm()
    Xo = X - ((X - X.mean(0)) @ d)[:, None] * d
    assert float(((Xe - X) ** 2).sum(1).mean()) <= float(((Xo - X) ** 2).sum(1).mean()) + 1e-6


def _plant(eng, layer=2, n_per_class=9, tag="rv", seed=0):
    g = torch.Generator().manual_seed(seed)
    u = torch.randn(eng.d, generator=g)
    u /= u.norm()
    pos, neg = [], []
    for i in range(2 * n_per_class):
        name = f"{tag}{i}"
        eng.call("ctx_add", {"name": name, "text": "one two three four"})
        T_ = len(eng.ctx[name]["ids"])
        sign = 1.0 if i < n_per_class else -1.0
        eng.cache[(name, "resid", layer)] = sign * 1.5 * u[None] + 0.5 * torch.randn(T_, eng.d, generator=g)
        (pos if sign > 0 else neg).append(name)
    return pos, neg


def test_entry_metadata_controls_and_json(eng):
    pos, neg = _plant(eng)
    r = eng.call("eraser_fit", {"name": "rv", "pos_ctxs": pos, "neg_ctxs": neg, "layer": 2, "pos": "all", "seed": 3})
    e = eng.dirs["rv"]
    assert e["kind"] == "eraser" and "eraser_fit" in e["how"] and "2" in e["how"]
    assert {"mean", "L", "R", "rank"} <= set(e) and e["rank"] == r["rank"] == 1
    assert "control_shuffled_labels" in r and r["control_shuffled_labels"]["probe_heldout_acc_after"] > 0.8
    assert r["probe_heldout_acc_before"] > 0.9 and r["probe_heldout_acc_after"] < 0.75
    held = set(r["heldout_ctxs"])
    assert held and held < set(pos + neg) and held & set(pos) and held & set(neg)
    # deterministic in seed
    r2 = eng.call("eraser_fit", {"name": "rv", "pos_ctxs": pos, "neg_ctxs": neg, "layer": 2, "pos": "all", "seed": 3})
    assert r2["heldout_ctxs"] == r["heldout_ctxs"] and r2["probe_heldout_acc_after"] == r["probe_heldout_acc_after"]
    json.dumps(r)
    json.dumps(eng.call("info", {}))
    # msd matches its definition on the fit data
    from interpctl.ops_erase import leace_apply
    X = torch.cat([eng._cached(n, "resid", 2) for n in pos + neg]).double()
    msd = float(((leace_apply(X, e).double() - X) ** 2).sum(1).mean())
    assert abs(msd - r["msd"]) < 1e-3 * msd
    # docstring states the persistent form is approximate
    assert "NOT exact" in type(eng).op_eraser_fit.__doc__ or "not exact" in type(eng).op_eraser_fit.__doc__


def test_hook_matches_patch_of_erased_value_and_other_modes_unchanged(eng):
    from interpctl.ops_erase import leace_apply

    pos, neg = ["r_TT", "r_TF"], ["r_FT", "r_FF"]
    eng.call("eraser_fit", {"name": "rh", "pos_ctxs": pos, "neg_ctxs": neg, "layer": 1, "pos": "all", "ridge": 1e-1})
    c = eng._get_ctx("r_TT")
    # ablate mode=leace at decision == patch of the erased clean activation at decision (independent route)
    dpos = eng._pos(c, "decision")
    val = leace_apply(eng._cached("r_TT", "resid", 1)[dpos], eng.dirs["rh"])
    iv_l = eng._resolve_ivs(c, [{"kind": "ablate", "mode": "leace", "eraser": "rh", "layer": 1}])
    iv_p = eng._resolve_ivs(c, [{"kind": "patch", "src": "r_TT", "layer": 1}])
    iv_p[0]["val"] = val
    rows = [list(c["ids"])]
    lp_l, _ = eng._forward(rows, [iv_l])
    lp_p, _ = eng._forward(rows, [iv_p])
    assert float((lp_l[0] - lp_p[0]).abs().max()) < 1e-4
    # batched with another (longer, unintervened) row: the erased row is unchanged, the other row is clean
    c2 = eng._get_ctx("r_FF")
    rows2 = [list(c["ids"]), list(c2["ids"]) + list(c2["ids"])]
    lp_b, _ = eng._forward(rows2, [iv_l, []])
    lp_c, _ = eng._forward([rows2[1]], [[]])
    assert float((lp_b[0] - lp_l[0]).abs().max()) < 1e-4
    assert float((lp_b[1] - lp_c[0]).abs().max()) < 1e-4
    # default ablate (zero) still zeroes
    iv_z = eng._resolve_ivs(c, [{"kind": "ablate", "layer": 1}])
    assert iv_z[0]["kind"] == "zero"
    # the eraser entry is not mutated by applying it
    m0 = eng.dirs["rh"]["mean"].clone()
    eng.call("run", {"ctx": "r_TT", "ivs": [{"kind": "ablate", "mode": "leace", "eraser": "rh", "layer": 1}]})
    assert torch.equal(m0, eng.dirs["rh"]["mean"])


def test_errors(eng):
    from interpctl.engine import LabError

    if "rh" not in eng.dirs:
        eng.call("eraser_fit", {"name": "rh", "pos_ctxs": ["r_TT", "r_TF"], "neg_ctxs": ["r_FT", "r_FF"], "layer": 1,
                                "pos": "all", "ridge": 1e-1})
    with pytest.raises(LabError, match="resid"):
        eng.call("run", {"ctx": "r_TT", "ivs": [{"kind": "ablate", "mode": "leace", "eraser": "rh", "layer": 1, "site": "mlp"}]})
    with pytest.raises(LabError, match="'dir'"):
        eng.call("run", {"ctx": "r_TT", "ivs": [{"kind": "ablate", "mode": "leace", "eraser": "rh_delta", "layer": 1}]})
    with pytest.raises(LabError):
        eng.call("run", {"ctx": "r_TT", "ivs": [{"kind": "ablate", "mode": "leace", "layer": 1}]})
    with pytest.raises(LabError):
        eng.call("eraser_fit", {"name": "x", "pos_ctxs": ["r_TT", "r_TF"], "neg_ctxs": ["r_TF", "r_FF"], "layer": 1})
    with pytest.raises(LabError):
        eng.call("eraser_fit", {"name": "x", "pos_ctxs": ["r_TT", "r_TF"], "neg_ctxs": ["r_FT", "r_FF"], "layer": 1,
                                "site": "mlp"})


def test_eraser_used_as_direction_names_kind(eng):
    """Shared rule: an op that needs a 'dir' given an eraser raises LabError naming the kind it got."""
    from interpctl.engine import LabError

    if "rh" not in eng.dirs:
        eng.call("eraser_fit", {"name": "rh", "pos_ctxs": ["r_TT", "r_TF"], "neg_ctxs": ["r_FT", "r_FF"], "layer": 1,
                                "pos": "all", "ridge": 1e-1})
    with pytest.raises(LabError, match="eraser"):
        eng.call("run", {"ctx": "r_TT", "ivs": [{"kind": "steer", "dir": "rh", "layer": 1, "alpha": 2.0}]})


def _ensure_rh(eng):
    if "rh" not in eng.dirs:
        eng.call("eraser_fit", {"name": "rh", "pos_ctxs": ["r_TT", "r_TF"], "neg_ctxs": ["r_FT", "r_FF"], "layer": 1,
                                "pos": "all", "ridge": 1e-1})


def test_layer_defaults_to_fit_layer_and_mismatch_rejected(eng):
    """No layer -> the eraser's fit layer (same logits as layer=fit layer); another layer -> LabError naming both."""
    from interpctl.engine import LabError

    _ensure_rh(eng)
    c = eng._get_ctx("r_TT")
    r = eng._resolve_ivs(c, [{"kind": "ablate", "mode": "leace", "eraser": "rh"}])
    assert r[0]["layer"] == 1
    a = eng.call("run", {"ctx": "r_TT", "ivs": [{"kind": "ablate", "mode": "leace", "eraser": "rh", "pos": "all"}]})
    b = eng.call("run", {"ctx": "r_TT", "ivs": [{"kind": "ablate", "mode": "leace", "eraser": "rh", "pos": "all", "layer": 1}]})
    assert a["metric_intervened"] == b["metric_intervened"]
    with pytest.raises(LabError, match="layer 1.*layer 0|fit at layer 1"):
        eng.call("run", {"ctx": "r_TT", "ivs": [{"kind": "ablate", "mode": "leace", "eraser": "rh", "layer": 0}]})


def test_missing_or_unknown_eraser_without_layer_is_laberror(eng):
    """User mistake (no eraser= / unknown eraser name, no layer=) must be a LabError about the eraser, not KeyError 'layer'."""
    from interpctl.engine import LabError

    for iv in ({"kind": "ablate", "mode": "leace"}, {"kind": "ablate", "mode": "leace", "eraser": "nope"}):
        with pytest.raises(LabError, match="eraser"):
            eng.call("run", {"ctx": "r_TT", "ivs": [iv]})


def test_leace_with_generation(eng):
    _ensure_rh(eng)
    r = eng.call("run", {"ctx": "r_TT", "generate": 3,
                         "ivs": [{"kind": "ablate", "mode": "leace", "eraser": "rh", "pos": "all"}]})
    json.dumps(r)


def test_leace_iv_acts_on_the_residual(eng):
    """A leace iv must act (not be silently dropped): erasing with a strongly shifted mean moves the metric, in the trace core."""
    _ensure_rh(eng)
    saved = eng.dirs["rh"]
    e = dict(saved)
    e["mean"] = saved["mean"] + 50.0  # make the erasure move the residual a lot so a no-op is visible
    eng.dirs["rh_big"] = e
    iv = [{"kind": "ablate", "mode": "leace", "eraser": "rh_big", "layer": 1, "pos": "all"}]
    r = eng.call("run", {"ctx": "r_TT", "ivs": iv})
    assert r["metric_intervened"] != r["metric"]


def test_shuffled_label_control_not_degenerate(eng):
    """The shuffled-label control must not be the real labels (or their complement, which gives the same eraser).
    With a strong planted label, erasing a genuinely shuffled label leaves the probe accurate, so the control's
    after-accuracy should stay high; if no non-degenerate shuffle exists (1 training context per class), the control
    should say so (None) rather than report chance and look like 'erasure is not specific'."""
    for npc in (2, 3):
        pos, neg = _plant(eng, n_per_class=npc, tag=f"sh{npc}_", seed=npc)
        for seed in range(6):
            r = eng.call("eraser_fit", {"name": "sh", "pos_ctxs": pos, "neg_ctxs": neg, "layer": 2, "pos": "all", "seed": seed})
            assert r["probe_heldout_acc_before"] >= 0.85
            c = r["control_shuffled_labels"]
            if c is None or c.get("probe_heldout_acc_after") is None:
                continue
            assert c["probe_heldout_acc_after"] >= 0.75, (npc, seed, r)


# ---- round 3 checks -------------------------------------------------------------------------------------------------

def test_erased_fit_data_has_zero_label_covariance_on_engine_entry(eng):
    """The stored eraser (d >> n, ridge > 0) still zeroes Cov(x', y) on its own fit data, and is idempotent
    (an oblique projector: applying it twice equals applying it once)."""
    from interpctl.ops_erase import leace_apply

    pos, neg = _plant(eng, layer=2, n_per_class=5, tag="cv", seed=7)
    eng.call("eraser_fit", {"name": "cv", "pos_ctxs": pos, "neg_ctxs": neg, "layer": 2, "pos": "all"})
    e = eng.dirs["cv"]
    X = torch.cat([eng._cached(n, "resid", 2) for n in pos + neg]).double()
    y = torch.cat([torch.full((len(eng._cached(n, "resid", 2)),), 1.0 if n in pos else 0.0, dtype=torch.float64)
                   for n in pos + neg])
    Xe = leace_apply(X, e).double()
    cov0 = ((X - X.mean(0)) * (y - y.mean())[:, None]).mean(0).norm()
    cov1 = ((Xe - Xe.mean(0)) * (y - y.mean())[:, None]).mean(0).norm()
    assert float(cov1) < 1e-3 * float(cov0)
    Xee = leace_apply(Xe.float(), e).double()
    assert float((Xee - Xe).abs().max()) < 1e-3 * float(Xe.abs().max())


def test_dir_show_on_eraser_hides_tensors(eng):
    _ensure_rh(eng)
    s = eng.call("dir_show", {"name": "rh"})
    assert s["kind"] == "eraser" and "eraser_fit" in s["how"]
    for k in ("mean", "L", "R", "vec"):
        assert "values" not in s[k]
    json.dumps(s)
    assert "values" in eng.call("dir_show", {"name": "rh", "vector": True})["R"]


def test_persistent_form_project_out_accepts_delta_rejects_eraser(eng):
    """Spec: project_out with the eraser's subspace (<name>_delta) is the documented persistent approximation; the
    eraser entry itself is not a 'dir' and must be rejected with a LabError naming the kind."""
    from interpctl.engine import LabError

    _ensure_rh(eng)
    p = "model.layers.0.mlp.down_proj.weight"
    with pytest.raises(LabError, match="eraser"):
        eng.call("weights_edit", {"param": p, "op": "project_out", "dir": "rh"})
    try:
        eng.call("weights_edit", {"param": p, "op": "project_out", "dir": "rh_delta"})
    finally:
        eng.call("weights_reset", {})


def test_argument_names_match_spec():
    import inspect
    from interpctl.ops_erase import EraseOps

    ps = inspect.signature(EraseOps.op_eraser_fit).parameters
    assert {"name", "pos_ctxs", "neg_ctxs", "layer", "pos", "seed"} <= set(ps)
    assert ps["pos"].default == "decision"


def test_no_class_mean_difference_is_laberror_not_nan(eng):
    """If both classes have the same mean at (layer, pos) (e.g. contexts that only differ after `pos`), there is nothing
    to erase: eraser_fit must raise a LabError (or store a finite no-op eraser), never store NaN factors that turn every
    later ablate mode=leace into NaN logits."""
    from interpctl.engine import LabError

    names = []
    for i in range(6):
        n = f"nd{i}"
        eng.call("ctx_add", {"name": n, "text": "one two three four"})
        eng.cache[(n, "resid", 3)] = torch.ones(len(eng.ctx[n]["ids"]), eng.d)
        names.append(n)
    try:
        r = eng.call("eraser_fit", {"name": "nd", "pos_ctxs": names[:3], "neg_ctxs": names[3:], "layer": 3, "pos": "all"})
    except LabError:
        return
    e = eng.dirs["nd"]
    assert all(torch.isfinite(e[k]).all() for k in ("mean", "L", "R")), "eraser stored with NaN factors"
    assert r["msd"] == r["msd"], "msd is NaN"
    out = eng.call("run", {"ctx": "r_TT", "ivs": [{"kind": "ablate", "mode": "leace", "eraser": "nd", "pos": "all"}]})
    assert out["metric_intervened"] == out["metric_intervened"]
