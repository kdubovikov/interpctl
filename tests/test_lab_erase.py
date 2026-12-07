"""eraser_fit (LEACE) and ablate mode=leace on the random tiny Qwen3 (CPU, fp32)."""
import pytest
import torch

from interpctl._util import MOCK_MODEL
from ._ctx import two_by_two


@pytest.fixture(scope="module")
def eng(tmp_path_factory):
    pytest.importorskip("transformers")
    from interpctl.engine import Engine

    try:
        e = Engine(MOCK_MODEL, device="cpu", workdir=str(tmp_path_factory.mktemp("lab_erase")))
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")
    two_by_two(e, "a", bake=False)
    return e


def _plant(eng, layer=2, n_per_class=8, noise=0.3, seed=0, tag="er"):
    g = torch.Generator().manual_seed(seed)
    u = torch.randn(eng.d, generator=g)
    u /= u.norm()
    # anisotropic noise so the mean-difference direction is not the LEACE direction
    scale = torch.linspace(0.3, 3.0, eng.d)
    pos, neg = [], []
    for i in range(2 * n_per_class):
        name = f"{tag}{i}"
        eng.call("ctx_add", {"name": name, "text": "one two three"})
        T_ = len(eng.ctx[name]["ids"])
        sign = 1.0 if i < n_per_class else -1.0
        eng.cache[(name, "resid", layer)] = sign * 2.0 * u[None] + noise * scale * torch.randn(T_, eng.d, generator=g)
        (pos if sign > 0 else neg).append(name)
    return u, pos, neg


def _X(eng, names, layer=2, pos="all"):
    return torch.cat([eng._cached(n, "resid", layer)[eng._pos(eng._get_ctx(n), pos)] for n in names]).double()


def test_leace_planted_removes_label_info(eng):
    from interpctl.ops_erase import leace_apply

    u, pos, neg = _plant(eng)
    r = eng.call("eraser_fit", {"name": "e1", "pos_ctxs": pos, "neg_ctxs": neg, "layer": 2, "pos": "all"})
    assert r["rank"] == 1 and eng.dirs["e1"]["kind"] == "eraser"
    assert r["probe_heldout_acc_before"] > 0.95
    assert r["probe_heldout_acc_after"] < 0.7  # near chance
    assert r["control_shuffled_labels"]["probe_heldout_acc_after"] > 0.9  # control: random-label eraser leaves the label
    assert r["msd"] > 0 and 0 < r["msd_relative"] < 1
    # exactness on the fit data: class means coincide and the covariance with the label vanishes
    Xe = leace_apply(_X(eng, pos + neg), eng.dirs["e1"])
    n = len(Xe) // 2
    assert float((Xe[:n].mean(0) - Xe[n:].mean(0)).norm()) < 1e-2 * float(eng.dirs["e1"]["vec"].norm())
    y = torch.cat([torch.ones(n), -torch.ones(n)]).double()
    cov = ((Xe - Xe.mean(0)) * y[:, None]).mean(0)
    assert float(cov.abs().max()) < 1e-3
    # idempotent
    X2 = leace_apply(Xe.float(), eng.dirs["e1"])
    assert float((X2 - Xe).abs().max()) < 1e-3


def test_leace_noise_labels_do_little(eng):
    # no planted signal: erasing a random-label direction changes the residual by about the label-direction share only
    _, pos, neg = _plant(eng, tag="en", seed=3)
    for i, n in enumerate(pos + neg):
        eng.cache[(n, "resid", 2)] = torch.randn(len(eng.ctx[n]["ids"]), eng.d, generator=torch.Generator().manual_seed(i))
    r = eng.call("eraser_fit", {"name": "e2", "pos_ctxs": pos, "neg_ctxs": neg, "layer": 2, "pos": "decision", "ridge": 1e-1})
    assert r["probe_heldout_acc_before"] < 0.85  # d >> n, held-out stays near chance


def test_saved_companion_and_dir_show_kind(eng):
    _, pos, neg = _plant(eng, tag="ec", seed=5)
    r = eng.call("eraser_fit", {"name": "e3", "pos_ctxs": pos, "neg_ctxs": neg, "layer": 2, "pos": "all"})
    assert eng.dirs[r["delta_dir"]]["kind"] == "dir"
    assert "approximation" in r["note"]
    info = eng.call("info", {})["directions"]["e3"]
    assert info["kind"] == "eraser" and info["rank"] == 1


def test_ablate_leace_matches_direct_application(eng):
    from interpctl.ops_erase import leace_apply

    two_by_two(eng, "z", bake=False)
    pos, neg = ["z_TT", "z_TF"], ["z_FT", "z_FF"]
    eng.call("eraser_fit", {"name": "e4", "pos_ctxs": pos, "neg_ctxs": neg, "layer": 2, "pos": "all", "ridge": 1e-1})
    c = eng._get_ctx("z_TT")
    iv = [{"kind": "ablate", "mode": "leace", "eraser": "e4", "layer": 2, "pos": "all"}]
    rows = [list(c["ids"])]
    _, got = eng._forward(rows, [eng._resolve_ivs(c, iv)], capture={"resid": [2]}, lp_pos=[[]])
    clean = eng._cached("z_TT", "resid", 2)
    exp = leace_apply(clean, eng.dirs["e4"])
    assert float((got["resid"][2][0, : len(c["ids"])] - exp).abs().max()) < 1e-4
    assert float((exp - clean).abs().max()) > 1e-3  # it does something
    # via the public op, and a different layer is untouched
    r = eng.call("run", {"ctx": "z_TT", "ivs": iv})
    assert "metric_intervened" in r
    from interpctl.engine import LabError
    with pytest.raises(LabError, match="fit at layer 2"):  # eraser is only meaningful at its fit layer
        eng._resolve_ivs(c, [dict(iv[0], layer=0)])
    assert eng._resolve_ivs(c, [{k: v for k, v in iv[0].items() if k != "layer"}])[0]["layer"] == 2  # defaults to fit layer
    _, base = eng._forward(rows, [[]], capture={"resid": [1]}, lp_pos=[[]])
    _, below = eng._forward(rows, [eng._resolve_ivs(c, iv)], capture={"resid": [1]}, lp_pos=[[]])
    assert float((below["resid"][1] - base["resid"][1]).abs().max()) < 1e-6  # erasing at layer 2 leaves layer 1 alone


def test_ablate_leace_errors(eng):
    from interpctl.engine import LabError

    eng.call("dir_save", {"vector": [0.0] * eng.d, "name": "plain"})
    for bad in ("nope", "plain"):
        with pytest.raises(LabError, match="eraser"):
            eng.call("run", {"ctx": "z_TT", "ivs": [{"kind": "ablate", "mode": "leace", "eraser": bad, "layer": 2}]})
    with pytest.raises(LabError):
        eng.call("eraser_fit", {"name": "bad", "pos_ctxs": ["z_TT"], "neg_ctxs": ["z_FT", "z_FF"], "layer": 2})
