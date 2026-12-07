"""Z1: effective keys of
stored entries, as seen from one read position, and the decomposition of that read, for any DPLR layer in the form of
xarch.canon_x (delta rule / gated delta rule / RWKV-7).

With S_t = A_t S_{t-1} + k_t v_t^T, A_i = diag(d_i) + u_i w_i^T and o_t = S_t^T q_t, entry j (< = t) contributes

    o_t = sum_j a_{t,j} v_j,   a_{t,j} = <k~_j(t), q_t>,   k~_j(t) = A_t A_{t-1} ... A_{j+1} k_j

(k~_j(t) = k_j for j = t). k~_j(t) is the "effective key" of entry j at t: the key after every later transition
(decay, erase) has acted on it. Its norm relative to ||k_j|| is the entry's retention; q_t := k~_j(t) / ||k~_j(t)||
(times any positive scale) is the "oracle" query for entry j, the query that maximises a_{t,j} among queries of its
norm. xarch._ia computes the same a_{t,j} backwards from q_t; this module goes forwards from k_j, so that one pass
gives the effective keys of several entries independently of the query (tests/test_z1_oracle.py checks both agree).
gdn / xarch are imported, not modified.
"""
from __future__ import annotations

import torch


def eff_keys(c, t, pos):
    """c: (q, k, v, d, u, w) [B,H,T,*] fp32 (xarch.canon_x); pos [B,P] long entry positions (each <= t).
    -> k~ [B,P,H,dk]: the effective keys at read position t."""
    q, k, v, d, u, w = c
    B = k.shape[0]
    pos = torch.as_tensor(pos, device=k.device).long()
    if pos.dim() == 1:
        pos = pos[:, None]
    assert int(pos.max()) <= t
    ar = torch.arange(B, device=k.device)[:, None]
    x = k.permute(0, 2, 1, 3)[ar, pos].clone()                    # [B,P,H,dk]
    for i in range(int(pos.min()) + 1, t + 1):
        act = (i > pos)[..., None, None]
        di, ui, wi = d[:, None, :, i], u[:, None, :, i], w[:, None, :, i]       # [B,1,H,dk]
        xn = di * x + ui * (wi * x).sum(-1, keepdim=True)
        x = torch.where(act, xn, x)
    return x


def own_keys(c, pos):
    """The written keys k_j [B,P,H,dk] at pos (DPLR k: for the delta rule beta_j * k^_j)."""
    k = c[1]
    pos = torch.as_tensor(pos, device=k.device).long()
    if pos.dim() == 1:
        pos = pos[:, None]
    ar = torch.arange(k.shape[0], device=k.device)[:, None]
    return k.permute(0, 2, 1, 3)[ar, pos]


def read_terms(c, t, a=None):
    """-> a [B,H,t+1] (exact implicit attention row t) and av [B,H,t+1,dv] = a_{t,j} v_j (sum over j = o_t)."""
    from interpctl.recurrent import xarch
    if a is None:
        a = xarch._ia(c, t)
    v = c[2][:, :, :t + 1]
    return a, a[..., None] * v


def shares(av, groups):
    """av [B,H,J,dv]; groups {name: bool mask [B,J]} -> {name: (norm share [B,H], signed share [B,H])}:
    norm share = sum_{j in G} ||a_j v_j|| / sum_j ||a_j v_j||; signed share = <sum_{j in G} a_j v_j, o_t> / ||o_t||^2
    (the signed shares of a partition sum to 1)."""
    o = av.sum(2)                                                  # [B,H,dv]
    nrm = av.norm(dim=-1)                                          # [B,H,J]
    tot = nrm.sum(-1).clamp(min=1e-30)
    o2 = (o * o).sum(-1).clamp(min=1e-30)
    out = {}
    for n, m in groups.items():
        mm = m.to(av.dtype)[:, None, :]                            # [B,1,J]
        C = (av * mm[..., None]).sum(2)
        out[n] = ((nrm * mm).sum(-1) / tot, (C * o).sum(-1) / o2)
    return out


def oracle_query(kt, q_raw_t):
    """Oracle raw query: the direction of k~ [B,H,dk] with the host's raw query norm per head (q_raw_t [B,H,dk])."""
    return kt / kt.norm(dim=-1, keepdim=True).clamp(min=1e-30) * q_raw_t.norm(dim=-1, keepdim=True)
