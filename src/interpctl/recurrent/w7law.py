"""W7law: extremal (max-share) bounds of a linear head's read from its effective keys

A linear head reads a_{t,j} = <k~_j(t), q_t>. With the queried entry q among P entries, its share is
    share(q) = |a_q| / sum_j |a_j|.
The statistics here are maxima of that share over a *set of queries*, computed from the effective keys K~ [P, dk]:

  S_max      max over all q. Equals 1 whenever k~_q is not in the span of the other keys (rho > 0): the query
             orthogonal to the others ("zero-forcing") reads only the queried entry. Computed analytically from rho.
  S(gamma)   max over queries whose alignment with k~_q inside the keys' span is >= gamma,
             gamma = |cos(P_K q, k~_q)| (P_K the projection on span(K~); components of q outside the span change no a_j).
             S(1) = or_share (the oracle / matched-filter query q ∝ k~_q), S(gamma) = 1 for gamma <= rho, monotone.
             The realised query is feasible at its own gamma_obs, so share(q_t) <= S(gamma_obs) is a theorem.
  B_all      max over all q of the all-entry share |a_q| / sum_{j<=t} |a_j| (every stored entry): an L1 problem
             (min sum_{j!=q} |a_j| s.t. a_q = 1), < 1 only when k~_q is in the span of the other stored keys.

Coordinates: everything is computed in an orthonormal basis of span(K~), keys scaled so ||k~_q|| = 1, so that with
x = u + z (u the unit queried key, z ⟂ u) a_q = 1 and share = 1 / (1 + f(z)), f(z) = sum_{j!=q} |c_j + W_j . z|.
All maxima are found by a convex solver with best-iterate tracking (smoothed projected gradient for S(gamma), IRLS for
B_all); every candidate is feasible, so a reported value is a lower bound on the true maximum and is >= the share of
every candidate tried (matched filter, zero-forcing, the realised query).
"""
from __future__ import annotations

import math

import torch

DEGEN = 1e-6  # ||k~_q|| <= DEGEN * ||k_q||: the queried entry is erased below fp32 use (Z9's rule); bounds are NaN


def coords(K, qi):
    """K [N, P, dk] effective keys, qi [N] -> (Kc [N, P, r] key coordinates in an orthonormal basis of span(K)
    scaled so that ||kappa_q|| = 1, Qb [N, dk, r] the basis, kq_norm [N])."""
    K = K.double()
    N = K.shape[0]
    ar = torch.arange(N, device=K.device)
    Qb, R = torch.linalg.qr(K.transpose(1, 2))  # K^T = Qb R
    Kc = R.transpose(1, 2)  # [N, P, r]
    kq = Kc[ar, qi].norm(dim=-1)
    return Kc / kq.clamp_min(1e-300)[:, None, None], Qb, kq


def _cw(Kc, qi):
    """u (unit queried key), c_j = kappa_j . u, W_j = kappa_j - c_j u (rows ⟂ u), mask of the other entries."""
    N, P, r = Kc.shape
    ar = torch.arange(N, device=Kc.device)
    u = Kc[ar, qi]
    u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-300)
    c = (Kc * u[:, None]).sum(-1)
    W = Kc - c[..., None] * u[:, None]
    m = torch.ones(N, P, dtype=torch.bool, device=Kc.device)
    m[ar, qi] = False
    return u, c, W, m


def _f(c, W, m, z):
    """f(z) = sum_{j != q} |c_j + W_j z| for z [N, r] -> [N]."""
    return ((c + (W * z[:, None]).sum(-1)).abs() * m).sum(-1)


def share_of(Kc, x, qi):
    """Share of the queried entry for queries x [N, r] (coordinates) -> [N]."""
    a = (Kc * x[:, None]).sum(-1).abs()
    ar = torch.arange(Kc.shape[0], device=Kc.device)
    return a[ar, qi] / a.sum(-1).clamp_min(1e-300)


def rho_of(Kc, qi):
    """Distinctiveness rho: norm of the unit queried key's component outside the others' span (Z9 'distinct')."""
    N, P, r = Kc.shape
    kn = torch.nn.functional.normalize(Kc, dim=-1)
    u, _, _, m = _cw(Kc, qi)
    oth = kn[m].view(N, P - 1, r)
    Q, _ = torch.linalg.qr(oth.transpose(1, 2))
    res = u - torch.einsum("nrk,nk->nr", Q, torch.einsum("nrk,nr->nk", Q, u))
    return res.norm(dim=-1), res


def zero_forcing(Kc, qi):
    """z of the zero-forcing query (a_j = 0 for j != q, a_q = 1) and rho; z is NaN-free only where rho > 0."""
    rho, res = rho_of(Kc, qi)
    u, _, _, _ = _cw(Kc, qi)
    x = res / (rho ** 2).clamp_min(1e-300)[:, None]  # x . u = res . u / rho^2 = 1
    return x - u, rho


def query_coords(Qb, q, Kc, qi):
    """Realised query q [N, dk] -> (z_obs [N, r], gamma_obs [N] = in-span alignment, x [N, r] coordinates)."""
    x = torch.einsum("ndr,nd->nr", Qb, q.double())
    u, _, _, _ = _cw(Kc, qi)
    xu = (x * u).sum(-1)
    gam = xu.abs() / x.norm(dim=-1).clamp_min(1e-300)
    z = x / torch.where(xu.abs() > 1e-300, xu, torch.full_like(xu, 1e-300))[:, None] - u
    return z, gam, x


def _proj(z, u, R):
    z = z - (z * u).sum(-1, keepdim=True) * u
    n = z.norm(dim=-1, keepdim=True)
    return torch.where(n > R[:, None], z * (R[:, None] / n.clamp_min(1e-300)), z)


def frontier(Kc, qi, gamma, z0=(), iters=100, irls=25):
    """S(gamma) per problem: max share over queries with in-span alignment >= gamma [N] (gamma in (0, 1]).
    z0: extra feasible-or-projected starting candidates [N, r]. -> (S [N], z_best [N, r])."""
    u, c, W, m = _cw(Kc, qi)
    g = gamma.double().clamp(1e-6, 1.0)
    R = torch.sqrt((1.0 / g ** 2 - 1.0).clamp_min(0.0))
    zf, _ = zero_forcing(Kc, qi)
    zf = torch.nan_to_num(zf, nan=0.0, posinf=0.0, neginf=0.0)
    cands = [torch.zeros_like(u), _proj(zf, u, R)] + [_proj(torch.nan_to_num(z.double(), nan=0.0), u, R) for z in z0]
    fs = torch.stack([_f(c, W, m, z) for z in cands], 1)
    best_f, ib = fs.min(1)
    best_z = torch.stack(cands, 1)[torch.arange(len(ib), device=ib.device), ib]
    z = best_z.clone()
    step0 = (R.clamp(max=10.0) + 1e-3) * 0.3
    # (1) IRLS with the ball as a trust region: z = argmin sum_j w_j (c_j + W_j z)^2 s.t. ||z|| <= R, z ⟂ u
    # (secular equation solved by bisection on the multiplier in the eigenbasis of W^T D W)
    lam_lo = torch.full_like(R, -30.0)
    for k in range(irls):
        eps = max(1e-12, 0.5 ** k)
        res = c + (W * z[:, None]).sum(-1)
        w = m / torch.maximum(res.abs(), torch.full_like(res, eps))
        A = (W * w[..., None]).transpose(1, 2) @ W
        A = A + (u[:, :, None] * u[:, None, :]) * A.diagonal(dim1=1, dim2=2).sum(-1).clamp_min(1e-300)[:, None, None]
        b = ((W * (w * c)[..., None])).sum(1)
        trA = A.diagonal(dim1=1, dim2=2).sum(-1).clamp_min(1e-300)
        A = torch.nan_to_num(A / trA[:, None, None])
        b = torch.nan_to_num(b / trA[:, None])
        try:
            ev, V = torch.linalg.eigh(A)
        except RuntimeError:  # ill-conditioned batch element on the GPU solver: the CPU one (LAPACK) per batch
            ev, V = torch.linalg.eigh(A.cpu())
            ev, V = ev.to(A.device), V.to(A.device)
        bt = torch.einsum("nrs,nr->ns", V, b)
        sc = ev.abs().max(-1).values.clamp_min(1e-300)

        def znorm(lmb):
            return ((bt / (ev + lmb[:, None])) ** 2).sum(-1).sqrt()
        mu0 = sc * 1e-13
        inside = znorm(mu0) <= R
        lo, hi = lam_lo.clone(), torch.full_like(R, 30.0)
        for _ in range(40):
            mid = (lo + hi) / 2
            big = znorm(sc * 10.0 ** mid) > R
            lo, hi = torch.where(big, mid, lo), torch.where(big, hi, mid)
        mu = torch.where(inside, mu0, sc * 10.0 ** hi)
        zn = -torch.einsum("nrs,ns->nr", V, bt / (ev + mu[:, None]))
        z = _proj(zn, u, R)
        fz = _f(c, W, m, z)
        better = fz < best_f
        best_f = torch.where(better, fz, best_f)
        best_z = torch.where(better[:, None], z, best_z)
    z = best_z.clone()
    # (2) polish: smoothed projected (sub)gradient from the best point
    step0 = step0 * 0.1
    for k in range(iters):
        eps = max(1e-12, 1e-3 * 0.95 ** k)
        r_ = c + (W * z[:, None]).sum(-1)
        gz = ((r_ / torch.sqrt(r_ ** 2 + eps ** 2)) * m)[..., None].mul(W).sum(1)  # smoothed gradient
        gn = gz.norm(dim=-1, keepdim=True).clamp_min(1e-300)
        z = _proj(z - (step0 / math.sqrt(k + 1))[:, None] * gz / gn, u, R)
        fz = _f(c, W, m, z)
        better = fz < best_f
        best_f = torch.where(better, fz, best_f)
        best_z = torch.where(better[:, None], z, best_z)
        if k % 50 == 49:  # restart from the best point
            z = best_z.clone()
    return 1.0 / (1.0 + best_f), best_z


def allentry_max(Kc, qi, z0=(), iters=60, ridge=1e-10):
    """B_all: max over all queries of |a_q| / sum_j |a_j| over every entry of Kc (unconstrained), by IRLS on
    min sum_{j!=q} |c_j + W_j z|. -> (B [N], z_best)."""
    u, c, W, m = _cw(Kc, qi)
    N, P, r = Kc.shape
    zf, rho = zero_forcing(Kc, qi)
    zf = torch.nan_to_num(zf, nan=0.0, posinf=0.0, neginf=0.0)
    cands = [torch.zeros_like(u), zf] + [torch.nan_to_num(z.double(), nan=0.0) for z in z0]
    cands = [z - (z * u).sum(-1, keepdim=True) * u for z in cands]
    fs = torch.stack([_f(c, W, m, z) for z in cands], 1)
    best_f, ib = fs.min(1)
    best_z = torch.stack(cands, 1)[torch.arange(N, device=ib.device), ib]
    z = best_z.clone()
    eye = torch.eye(r, dtype=Kc.dtype, device=Kc.device)
    tr = (W ** 2).sum((1, 2)).clamp_min(1e-300)
    for k in range(iters):
        eps = max(1e-12, 0.5 ** k)
        res = c + (W * z[:, None]).sum(-1)
        w = m / torch.maximum(res.abs(), torch.full_like(res, eps))
        A = (W * w[..., None]).transpose(1, 2) @ W + (ridge * tr * w.sum(-1) / P)[:, None, None] * eye
        b = -((W * (w * c)[..., None])).sum(1)
        try:
            z = torch.linalg.solve(A, b)
        except RuntimeError:
            z = torch.linalg.lstsq(A, b).solution
        z = z - (z * u).sum(-1, keepdim=True) * u
        fz = _f(c, W, m, z)
        better = fz < best_f
        best_f = torch.where(better, fz, best_f)
        best_z = torch.where(better[:, None], z, best_z)
    return 1.0 / (1.0 + best_f), best_z


GAMMAS = (0.5,)  # S(1) = or_share is analytic; S(gamma_obs) is always computed


def head_bounds(K8, q, qi, Kall=None, qpos=None, kq_raw_norm=None, iters=100, gammas=GAMMAS):
    """All W7law statistics for N (item, head) problems.
    K8 [N, 8, dk] effective keys of the eight entries, q [N, dk] the canonical query at t, qi [N] the queried index;
    optional Kall [N, P, dk] every stored entry's effective key with the queried entry at index qpos [N] (B_all);
    kq_raw_norm [N] the written key's norm (degeneracy rule). -> dict of [N] tensors (float64, NaN where degenerate)."""
    N = K8.shape[0]
    Kc, Qb, kq = coords(K8, qi)
    out = {}
    degen = torch.zeros(N, dtype=torch.bool, device=K8.device)
    if kq_raw_norm is not None:
        degen = kq <= DEGEN * kq_raw_norm.double().clamp_min(1e-300)
    degen = degen | (kq <= 1e-300) | ~torch.isfinite(K8.double()).all(-1).all(-1)
    if degen.any():  # solve the erased problems on a harmless dummy key set; their outputs are NaN below
        K8 = K8.double().clone()
        K8[degen] = torch.eye(K8.shape[1], K8.shape[2], dtype=K8.dtype, device=K8.device)
        Kc, Qb, _ = coords(K8, qi)
    z_obs, gam, x = query_coords(Qb, q, Kc, qi)
    out["share_obs"] = share_of(Kc, x, qi)
    out["gamma_obs"] = gam
    rho, _ = rho_of(Kc, qi)
    out["rho"] = rho
    out["or_share"] = share_of(Kc, _cw(Kc, qi)[0], qi)
    out["S_max"] = (rho > 1e-9).double()  # analytic: zero-forcing reads only the queried entry
    S_obs, _ = frontier(Kc, qi, gam, z0=(z_obs,), iters=iters)
    out["S_obs"] = S_obs
    out["S_1"] = out["or_share"]
    for g in gammas:
        Sg, _ = frontier(Kc, qi, torch.full((N,), float(g), dtype=torch.float64, device=K8.device),
                         z0=(z_obs,) if g <= 1.0 else (), iters=iters)
        out[f"S_{g:g}"] = Sg
    if Kall is not None:
        Ka, Qa, kqa = coords(Kall, qpos)
        za, _, xa = query_coords(Qa, q, Ka, qpos)
        out["all_share_obs"] = share_of(Ka, xa, qpos)
        Ba, _ = allentry_max(Ka, qpos, z0=(za,))
        out["B_all"] = Ba
    for k, v in out.items():
        out[k] = torch.where(degen, torch.full_like(v, float("nan")), v)
    out["degenerate"] = degen.double()
    return out


def eff_keys_dev(cn, t, pos):
    """interpctl.ops_state.eff_keys on any device (the lab's builds its position mask on the CPU): effective keys
    k~_j(t) of the entries at positions pos of a canonical layer (batch row 0) -> [H, P, dk]."""
    q, k, v, d, u, w = (x[0] for x in cn)
    p = torch.as_tensor(pos, device=k.device)
    x = k[:, p].clone()
    for i in range(int(p.min()) + 1, t + 1):
        xn = d[:, i, None] * x + u[:, i, None] * (x * w[:, i, None]).sum(-1, keepdim=True)
        x = torch.where((i > p)[None, :, None], xn, x)
    return x


def eff_keys_diag(cn, t):
    """Closed form of eff_keys_dev for diagonal transitions (Mamba2: u = w = 0): k~_j(t) = k_j * prod_{i=j+1..t} d_i,
    every position 0..t -> [H, t+1, dk]."""
    q, k, v, d, u, w = (x[0] for x in cn)
    ld = torch.log(d[:, : t + 1].double().clamp_min(1e-300))
    cs = ld.cumsum(1)
    return (k[:, : t + 1].double() * torch.exp(cs[:, t: t + 1] - cs)).to(k.dtype)


def key_stats(K8, q, qi, kq_raw):
    """share / or_share / rho / ret_q of [H] heads from the eight effective keys (the lab's head_stats definitions)."""
    H = K8.shape[0]
    qv = torch.full((H,), int(qi), dtype=torch.long, device=K8.device)
    Kc, Qb, kq = coords(K8, qv)
    _, _, x = query_coords(Qb, q, Kc, qv)
    rho, _ = rho_of(Kc, qv)
    return {"share": share_of(Kc, x, qv).float(), "or_share": share_of(Kc, _cw(Kc, qv)[0], qv).float(),
            "rho": rho.float(), "ret_q": (K8[:, qi].norm(dim=-1) / kq_raw.clamp_min(1e-30)).float()}
