"""Head statistics (state_attn entries= columns, the head-statistic sweep metric), computed kernel-iv values and negative
state-iv positions on mock-linear (CPU fp32). References are independent helpers (tests/_ref/oracle.py, z8hooks.py)
and the lab's exact implicit attention; tests/test_lab_state_ops_fla.py re-runs them on the fla mocks (GPU)."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from ._ref import oracle as O  # noqa: E402
from ._ref import z8hooks as Z  # noqa: E402

from interpctl.ops_state import HEAD_STATS, arch_ia, head_stats  # noqa: E402

from .test_lab_state_ops import canon_of, eng, lp_rows, siv  # noqa: E402,F401

ENT = [4, 7, 10, 13, 16]  # five single-token "entries"; the queried one is index 2 (position 10)


def same(e, x, y):
    """Exactly equal on CPU; on a GPU the rows of one batch may differ at the platform's noise floor (MI210: ~5e-5 in log-probs)."""
    return torch.equal(x, y) if e.device == "cpu" else bool((x - y).abs().max() <= 1e-4)


def stat(name, l=1, h=1, entries=ENT, queried=2, **kw):
    return {"stat": name, "layer": l, "head": h, "entries": list(entries), "queried": queried, **kw}


# ---------------------------------------------------------------------------------------------------- negative positions
def test_negative_at_counts_from_the_end(eng):
    c = eng.ctx["r_dst"]
    T, J = len(c["ids"]), [5, 6]
    for at in (-3, -1, -(T - 7)):
        assert eng._resolve_ivs(c, [siv(1, J, at=at)])[0]["P"] == T + at
    lp = lp_rows(eng, [[siv(1, J, at=-3)], [siv(1, J, at=T - 3)], []])
    assert same(eng, lp[0], lp[1]) and (lp[0][-1] - lp[2][-1]).abs().max() > 1e-5
    from interpctl.engine import LabError

    with pytest.raises(LabError, match="after the last entry"):  # T - 20 = 4 is before the entries
        eng._resolve_ivs(c, [siv(1, J, at=-20)])
    with pytest.raises(LabError, match="before the start"):
        eng._resolve_ivs(c, [siv(1, J, at=-(T + 1))])


def test_negative_at_on_the_transformer_branch(eng, monkeypatch):
    """The fla transformer resolves state ivs through the same function (keys masked from the queries >= P, P <= max J allowed):
    at=-3 must be P = T-3 there too (it used to be P = -3, i.e. masked from every query, silently)."""
    c = eng.ctx["r_dst"]
    T = len(c["ids"])
    monkeypatch.setattr(eng.arch, "family", "fla_softmax")
    for J, at in (([5, 6], -3), ([T - 2], -3), ([2], -T)):
        iv = eng._resolve_state_iv(c, siv(0, J, at=at))
        assert iv["P"] == T + at and int(iv["pos_t"][0]) == T + at
    from interpctl.engine import LabError

    with pytest.raises(LabError, match="before the start"):
        eng._resolve_state_iv(c, siv(0, [5], at=-(T + 1)))


# ---------------------------------------------------------------------------------------------------- head_stats
@pytest.mark.parametrize("l", [0, 1])
def test_head_stats_match_the_study_helpers_and_exact_attention(eng, l):
    _, cn = canon_of(eng, "r_dst", l)
    t, qi = len(eng.ctx["r_dst"]["ids"]) - 1, 2
    st, Kt, pos = head_stats(cn, t, [[p] for p in ENT], qi)
    assert pos == ENT and Kt.shape == (eng.H, len(ENT), cn[1].shape[-1])
    ref = O.eff_keys(cn, t, torch.tensor([ENT]))[0].transpose(0, 1)  # [H, P, dk]
    assert (Kt - ref).abs().max() <= 1e-6 * ref.abs().max()
    a = arch_ia(cn, t)[0][:, ENT]  # [H, P] exact a_{t,j}
    a_k = (Kt * cn[0][0][:, t, None]).sum(-1)
    assert (a_k - a).abs().max() <= 1e-5 * a.abs().max()
    qv = torch.tensor([qi])
    assert torch.allclose(st["share"], Z.share8(a.T[None].transpose(1, 2), qv)[0], atol=1e-5)
    assert torch.equal(st["argmax"], (a.abs().argmax(-1) == qi).float())
    kt = Kt.transpose(0, 1)[None]  # [1, P, H, dk] for z8hooks
    assert torch.allclose(st["or_share"], Z.oracle_share(kt, qv)[0], atol=1e-5)
    assert torch.allclose(st["rho"], Z.distinct(kt, qv)[0], atol=1e-5)
    k0 = O.own_keys(cn, torch.tensor([ENT]))[0, qi]  # [H, dk]
    assert torch.allclose(st["ret_q"], Kt[:, qi].norm(dim=-1) / k0.norm(dim=-1), rtol=1e-5)
    r = eng.op_state_attn("r_dst", l, 1, top=t + 1)  # its retention / cos columns are the same quantities
    tok = {x["pos"]: x for x in r["tokens"]}
    assert abs(tok[10]["retention"] - float(st["ret_q"][1])) <= 1e-5 and abs(tok[10]["cos"] - float(st["cos_q"][1])) <= 1e-5
    cos = torch.tensor([tok[p]["cos"] for p in ENT])
    assert abs(float(st["contrast"][1]) - float(cos[qi] - cos[[0, 1, 3, 4]].mean())) <= 1e-5


def test_head_stats_groups(eng):
    _, cn = canon_of(eng, "r_dst", 1)
    t = 23
    g = [[3, 4, 5], [8, 9], [12]]
    st, _, pos = head_stats(cn, t, g, 0)
    a = arch_ia(cn, t)[0]
    A = torch.stack([a[:, x].abs().sum(-1) for x in g], 1)
    assert pos == [3, 4, 5, 8, 9, 12] and torch.allclose(st["share"], A[:, 0] / A.sum(-1), atol=1e-6)
    assert torch.allclose(st["a_q"], a[:, g[0]].sum(-1), atol=1e-6) and "or_share" not in st  # key statistics need single positions


# ---------------------------------------------------------------------------------------------------- state_attn columns
def test_state_attn_entries_columns_and_key_capture(eng):
    t = 23
    r = eng.op_state_attn("r_dst", 1, "all", entries=ENT, queried=2)
    _, cn = canon_of(eng, "r_dst", 1)
    st, Kt, _ = head_stats(cn, t, [[p] for p in ENT], 2)
    for h, p in enumerate(r["per_head"]):
        assert set(HEAD_STATS) <= set(p) and all(abs(p[n] - float(st[n][h])) <= 1e-6 for n in HEAD_STATS)
    K, q = np.load(r["array_keys"]), np.load(r["array_q"])
    assert r["entry_pos"] == ENT and K.shape == tuple(Kt.shape) and q.shape == (eng.H, Kt.shape[-1])
    a = np.einsum("hpd,hd->hp", K, q)
    assert np.abs(a - arch_ia(cn, t)[0][:, ENT].numpy()).max() <= 1e-5 * np.abs(a).max()
    one = eng.op_state_attn("r_dst", 1, 1, by="span", entries=[[3, 4], "a", 12], queried=0)  # span / list groups
    assert set(one["stats"]) == {"share", "argmax", "a_q", "cos_q", "contrast"}
    from interpctl.engine import LabError

    for kw, msg in (({"entries": [4]}, ">= 2"), ({"entries": ENT, "queried": 9}, "queried"), ({"entries": ENT}, "queried")):
        with pytest.raises(LabError, match=msg):
            eng.op_state_attn("r_dst", 1, "all", **kw)
    with pytest.raises(LabError, match="before the read position"):
        eng.op_state_attn("r_dst", 1, "all", query=[12], entries=ENT, queried=0)


# ---------------------------------------------------------------------------------------------------- the sweep metric
def test_head_stat_metric_equals_head_stats_and_moves_under_removal(eng):
    c = eng.ctx["r_dst"]
    _, cn = canon_of(eng, "r_dst", 1)
    for name in HEAD_STATS:
        m = stat(name)
        assert eng._eval_metric(c, m, [[]])[0] == pytest.approx(float(head_stats(cn, 23, [[p] for p in ENT], 2)[0][name][1]), abs=1e-6)
    m = stat("share")
    q_iv = {"kind": "kernel", "arg": "q", "layer": 1, "pos": [23], "heads": [1], "src": "r_src"}
    base, up, same_l, kq = eng._eval_metric(c, m, [[], eng._resolve_ivs(c, [siv(0, [10])]), eng._resolve_ivs(c, [siv(1, [10])]),
                                                 eng._resolve_ivs(c, [q_iv])])
    assert abs(up - base) > 1e-4 and abs(kq - base) > 1e-4  # an upstream removal / a q override of the read head move it ...
    assert abs(same_l - base) <= (0.0 if eng.device == "cpu" else 1e-5)  # ... a removal from the read layer's own state does not: the statistic is of the layer's kernel arguments
    two = eng._eval_metric(c, stat("share", pos=[20, 23]), [[]])[0]  # several read positions are averaged
    want = np.mean([float(head_stats(cn, t, [[p] for p in ENT], 2)[0]["share"][1]) for t in (20, 23)])
    assert two == pytest.approx(want, abs=1e-6)


def test_sweeps_rank_heads_by_a_head_statistic(eng):
    m = stat("contrast", l=1, h=1)
    r = eng.op_state_sweep("r_dst", [10], layers=[0, 1], per_head=True, metric=m)
    arr = np.load(r["array"])
    assert arr.shape == (2, eng.H) and np.isfinite(arr).all() and r["do_t_rel_err"] is None
    assert np.abs(arr[0]).max() > 1e-4 and np.abs(arr[1]).max() <= 1e-5  # layer 0 removals move layer 1's read; layer 1's own state does not enter
    k = eng.op_kernel_sweep("r_src", "r_dst", arg="q", pos=[23], layers=[1], per_head=True, metric=stat("share", l=1, h=1))
    ka = np.load(k["array"])
    assert ka.shape == (1, eng.H) and all(abs(ka[0, h]) <= 1e-5 for h in range(eng.H) if h != 1) and np.isfinite(ka[0, 1])
    via = eng.call("state_sweep", {"ctx": "r_dst", "entries": [10], "layers": [0], "metric": m})  # server path, per layer
    assert via["change"][0] == pytest.approx(eng._eval_metric(eng.ctx["r_dst"], m, [eng._resolve_ivs(eng.ctx["r_dst"], [siv(0, [10])])])[0] - via["clean"], abs=1e-4)


def test_head_stat_metric_errors(eng):
    from interpctl.engine import LabError

    c = eng.ctx["r_dst"]
    for m, msg in ((stat("zap"), "stat must be"), (stat("share", l=7), "out of range"), (stat("share", h=None), "head="),
                   (stat("or_share", entries=[[3, 4], [8, 9]], queried=0), "one position per"), (stat("share", queried=5), "queried"),
                   (stat("share", pos=[8]), "before the read position")):
        with pytest.raises(LabError, match=msg):
            eng._eval_metric(c, m, [[]])
    with pytest.raises(LabError, match="head-statistic"):  # readout-only paths (atp, eap, path_patch logits, ...) refuse it
        eng._readout_plan(c, stat("share"))
    with pytest.raises(LabError, match="head statistic"):
        eng.op_state_attn("r_dst", 1, 1, metric=stat("share"))


# ---------------------------------------------------------------------------------------------------- computed kernel values
def test_kernel_iv_value_is_exact_and_broadcasts(eng, tmp_path):
    c = eng.ctx["r_dst"]
    l, P = 1, [20]
    clean_q = eng._cached("r_dst", "k:q", l)[P]  # [1, H, dk]
    src_q = eng._cached("r_src", "k:q", l)[P]
    path = tmp_path / "q.npy"
    np.save(path, src_q.numpy())
    kiv = lambda **kw: {"kind": "kernel", "arg": "q", "layer": l, "pos": P, **kw}  # noqa: E731
    lp = lp_rows(eng, [[], [kiv(value=clean_q.tolist())], [kiv(src="r_src")], [kiv(value=str(path))],
                       [kiv(heads=[1], value=src_q[0, 1].tolist())], [kiv(heads=[1], src="r_src")]])
    assert (lp[0] - lp[1]).abs().max() <= (1e-5 if eng.device == "cpu" else 1e-4)  # the clean value itself: identity up to batch-row noise (the cache came from a batch-1 forward)
    assert same(eng, lp[2], lp[3]) and same(eng, lp[4], lp[5])  # = the src patch; [dh] broadcast over positions / heads
    assert (lp[2][20:] - lp[0][20:]).abs().max() > 1e-5
    oracle = eng.op_state_attn("r_dst", l, "all", query=P, entries=ENT, queried=2)
    K = np.load(oracle["array_keys"])
    lp2 = lp_rows(eng, [[kiv(heads=[1], value=K[1, 2].tolist())]])  # an effective key as the oracle query
    assert torch.isfinite(lp2[0]).all()
    from interpctl.engine import LabError

    with pytest.raises(LabError, match="does not broadcast"):
        eng._resolve_ivs(c, [kiv(value=[1.0, 2.0, 3.0])])
