"""CPU tests for interpctl.recurrent.w7law (W7law extremal bounds) on random key sets (no model weights)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

R_ = Path(__file__).resolve().parents[1]
from interpctl.recurrent import w7law as W  # noqa: E402


@pytest.fixture(autouse=True)
def _no_grad():
    """These tests run without autograd; scoped to this module so other test files keep the default grad mode."""
    with torch.no_grad():
        yield


def _keys(N=6, P=8, dk=16, mix=0.0, seed=0):
    """Random effective keys; mix > 0 adds a shared component (collinear keys, as late layers)."""
    g = torch.Generator().manual_seed(seed)
    K = torch.randn(N, P, dk, generator=g, dtype=torch.float64)
    if mix:
        K = K + mix * torch.randn(N, 1, dk, generator=g, dtype=torch.float64)
    qi = torch.randint(0, P, (N,), generator=g)
    return K, qi


def test_or_share_and_rho_match_lab_definitions():
    from interpctl.ops_state import head_stats

    K, qi = _keys(N=1, P=8, dk=12, mix=1.5, seed=3)
    T = 8
    # a canonical layer whose effective keys at t = T-1 are the written keys (no transitions): d = 1, u = w = 0
    q = torch.randn(1, 1, T, 12, dtype=torch.float64).float()
    k = K[:, None].float()
    cn = (q, k, torch.randn(1, 1, T, 4), torch.ones_like(k), torch.zeros_like(k), torch.zeros_like(k))
    st, Kt, _ = head_stats(cn, T - 1, [[p] for p in range(8)], int(qi[0]))
    out = W.head_bounds(K, q[0, :, T - 1].double(), qi, iters=50, gammas=(1.0,))
    assert abs(float(out["or_share"][0]) - float(st["or_share"][0])) < 1e-5
    assert abs(float(out["rho"][0]) - float(st["rho"][0])) < 1e-5
    assert abs(float(out["share_obs"][0]) - float(st["share"][0])) < 1e-5
    assert abs(float(out["S_1"][0]) - float(st["or_share"][0])) < 1e-6  # S(1) = matched filter


def test_query_outside_span_does_not_change_share():
    K, qi = _keys(N=4, P=8, dk=20, seed=1)
    Kc, Qb, _ = W.coords(K, qi)
    q = torch.randn(4, 20, dtype=torch.float64)
    a = (K * q[:, None]).sum(-1).abs()
    s_direct = a[torch.arange(4), qi] / a.sum(-1)
    _, _, x = W.query_coords(Qb, q, Kc, qi)
    assert torch.allclose(W.share_of(Kc, x, qi), s_direct, atol=1e-10)


def test_s_max_is_one_when_rho_positive():
    K, qi = _keys(N=5, P=8, dk=16, mix=2.0, seed=2)
    Kc, _, _ = W.coords(K, qi)
    zf, rho = W.zero_forcing(Kc, qi)
    u = W._cw(Kc, qi)[0]
    assert (rho > 1e-3).all()
    assert torch.allclose(W.share_of(Kc, u + zf, qi), torch.ones(5, dtype=torch.float64), atol=1e-9)


@pytest.mark.parametrize("mix", [0.0, 2.0])
def test_frontier_upper_bounds_random_queries_and_is_monotone(mix):
    K, qi = _keys(N=8, P=8, dk=10, mix=mix, seed=4)
    Kc, Qb, _ = W.coords(K, qi)
    gs = [1.0, 0.8, 0.5, 0.3]
    S = [W.frontier(Kc, qi, torch.full((8,), g, dtype=torch.float64), iters=300)[0] for g in gs]
    for a, b in zip(S, S[1:]):
        assert (b >= a - 1e-9).all()  # lower gamma -> larger feasible set
    rho, _ = W.rho_of(Kc, qi)
    g = torch.Generator().manual_seed(9)
    for _ in range(200):
        q = torch.randn(8, 10, generator=g, dtype=torch.float64)
        _, gam, x = W.query_coords(Qb, q, Kc, qi)
        s = W.share_of(Kc, x, qi)
        for gv, Sv in zip(gs, S):
            ok = gam >= gv
            assert (s[ok] <= Sv[ok] + 1e-9).all()
    # at gamma just below rho the frontier reaches 1
    S_rho = W.frontier(Kc, qi, (rho * 0.999).clamp_min(1e-3), iters=300)[0]
    assert (S_rho > 0.999).all()


def test_frontier_matches_slsqp():
    scipy = pytest.importorskip("scipy.optimize")
    K, qi = _keys(N=6, P=8, dk=9, mix=1.0, seed=5)
    Kc, _, _ = W.coords(K, qi)
    u, c, Wm, m = W._cw(Kc, qi)
    for gv in (0.9, 0.6):
        S, _ = W.frontier(Kc, qi, torch.full((6,), gv, dtype=torch.float64), iters=600)
        R2 = 1 / gv ** 2 - 1
        for n in range(6):
            cn, Wn, mn, un = c[n].numpy(), Wm[n].numpy(), m[n].numpy(), u[n].numpy()
            best = np.inf
            for s0 in range(6):
                z0 = np.random.default_rng(s0).normal(size=un.shape) * 0.1
                res = scipy.minimize(lambda z: np.sum(np.sqrt((cn + Wn @ z) ** 2 + 1e-14) * mn), z0, method="SLSQP",
                                     constraints=[{"type": "ineq", "fun": lambda z: R2 - z @ z},
                                                  {"type": "eq", "fun": lambda z: z @ un}], options={"maxiter": 500})
                z = res.x
                if z @ z <= R2 + 1e-8 and abs(z @ un) < 1e-8:
                    best = min(best, np.sum(np.abs(cn + Wn @ z) * mn))
            s_ref = 1 / (1 + best)
            assert float(S[n]) >= s_ref - 2e-4, (gv, n, float(S[n]), s_ref)


def test_allentry_max_matches_lp():
    opt = pytest.importorskip("scipy.optimize")
    K, qi = _keys(N=4, P=30, dk=12, mix=1.0, seed=6)  # P > dk: the bound is < 1
    Kc, _, _ = W.coords(K, qi)
    B, _ = W.allentry_max(Kc, qi)
    u, c, Wm, m = W._cw(Kc, qi)
    for n in range(4):
        cn, Wn = c[n].numpy()[m[n].numpy()], Wm[n].numpy()[m[n].numpy()]
        r, J = Wn.shape[1], Wn.shape[0]
        # variables [z (r), t (J)]: min sum t, -t <= c + W z <= t, u . z = 0
        cost = np.r_[np.zeros(r), np.ones(J)]
        A = np.block([[Wn, -np.eye(J)], [-Wn, -np.eye(J)]])
        b = np.r_[-cn, cn]
        res = opt.linprog(cost, A_ub=A, b_ub=b, A_eq=np.r_[u[n].numpy(), np.zeros(J)][None], b_eq=[0.0],
                          bounds=[(None, None)] * (r + J), method="highs")
        ref = 1 / (1 + res.fun)
        assert ref < 0.999
        assert abs(float(B[n]) - ref) < 2e-3, (n, float(B[n]), ref)


def test_head_bounds_ceiling_and_degenerate():
    K, qi = _keys(N=6, P=8, dk=16, mix=1.5, seed=7)
    q = torch.randn(6, 16, dtype=torch.float64)
    K[0, qi[0]] *= 1e-9  # erased queried entry
    kraw = torch.ones(6, dtype=torch.float64) * K[1:, :].norm(dim=-1).mean()
    Kall = torch.cat([K, torch.randn(6, 20, 16, dtype=torch.float64)], 1)
    out = W.head_bounds(K, q, qi, Kall=Kall, qpos=qi, kq_raw_norm=kraw, iters=200)
    assert torch.isnan(out["S_obs"][0]) and out["degenerate"][0] == 1
    ok = ~torch.isnan(out["S_obs"])
    assert (out["share_obs"][ok] <= out["S_obs"][ok] + 1e-12).all()
    assert (out["S_obs"][ok] <= 1 + 1e-12).all()
    assert (out["all_share_obs"][ok] <= out["B_all"][ok] + 1e-12).all()
    assert (out["or_share"][ok] <= out["S_obs"][ok] + 1e-12).all()  # S(gamma_obs) >= S(1): z = 0 is feasible
