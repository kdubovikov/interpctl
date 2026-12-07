"""Z8: key-geometry
statistics of the eight city entries and the key-conv tap edit, kept separate so that nothing already used is modified.

  kcol(keys)            keys [B,P,H,d] -> mean off-diagonal |cos| among the P keys per head [B,H].
  kcol_w(keys)          the norm-weighted version  sum_{i!=j} |<k_i,k_j>| / sum_{i!=j} ||k_i|| ||k_j||  [B,H] (with
                        effective keys k~ this weights each pair of entries by their retentions).
  share8(a8, qi)        a8 [B,H,P] implicit-attention weights at the P city entries -> |a_q| / sum_j |a_j| [B,H].
  oracle_share(kt, qi)  kt [B,P,H,d] effective keys -> the share8 that the query q ∝ k~_q would get, computed
                        analytically (a_j = <k~_j, q>; no forward, no intervention) [B,H].
  distinct(keys, qi)    ||component of k^_q orthogonal to span{k^_j : j != q}|| (unit keys) [B,H]: 1 = the queried
                        key is fully separable from the other seven by some query, 0 = it lies in their span.
  keys_tap(m, X, cp, tap, src=None)
                        raw key of an fla (Gated)DeltaNet layer m (k_proj -> causal depthwise k_conv1d -> activation,
                        before the in-kernel l2-norm) at positions cp [B,P] from the layer input X [B,T,D], with conv
                        tap `tap` (-3..0; None = no edit) removed (src None) or with that tap's input row replaced by
                        k_proj(X) at positions src [B,P] -> [B,P,H,dk] (W2's keys_with_tap_zeroed, plus the source).
  onorm_out(module, t)  context manager: the module's o_norm output at position t, [B,H,dv] fp32 (fla layers, whose
                        o_norm acts on [B,T,H,dv]); rec["o"] is set after the forward.
tests/test_z8_hooks.py checks each on random toys (CPU).
"""
from __future__ import annotations
import contextlib

import torch
import torch.nn.functional as F


def _offdiag(P, dev):
    return ~torch.eye(P, dtype=torch.bool, device=dev)


def kcol(keys):
    kn = F.normalize(keys.float(), dim=-1)
    G = torch.einsum("bphk,bqhk->bhpq", kn, kn).abs()
    return G[:, :, _offdiag(keys.shape[1], keys.device)].mean(-1)


def kcol_w(keys):
    k = keys.float()
    G = torch.einsum("bphk,bqhk->bhpq", k, k).abs()
    n = k.norm(dim=-1).permute(0, 2, 1)                              # [B,H,P]
    N = n[..., :, None] * n[..., None, :]
    off = _offdiag(keys.shape[1], keys.device)
    return G[:, :, off].sum(-1) / N[:, :, off].sum(-1).clamp(min=1e-30)


def share8(a8, qi):
    a = a8.abs().float()
    ar = torch.arange(a.shape[0], device=a.device)
    qi = torch.as_tensor(qi, device=a.device).long()
    return a[ar, :, qi] / a.sum(-1).clamp(min=1e-30)


def oracle_share(kt, qi):
    k = kt.float()
    ar = torch.arange(k.shape[0], device=k.device)
    qi = torch.as_tensor(qi, device=k.device).long()
    kq = k[ar, qi]                                                    # [B,H,d]
    a = torch.einsum("bphk,bhk->bhp", k, kq)                          # a_j for q = k~_q (scale-free share)
    return share8(a, qi)


def distinct(keys, qi):
    kn = F.normalize(keys.float(), dim=-1)                            # [B,P,H,d]
    B, P, H, d = kn.shape
    qi = torch.as_tensor(qi, device=kn.device).long()
    ar = torch.arange(B, device=kn.device)
    kq = kn[ar, qi]                                                   # [B,H,d]
    keep = torch.ones(B, P, dtype=torch.bool, device=kn.device)
    keep[ar, qi] = False
    O = kn[keep].view(B, P - 1, H, d).permute(0, 2, 3, 1)             # [B,H,d,P-1]
    Q, _ = torch.linalg.qr(O)                                         # orthonormal basis of the others' span
    r = kq - torch.einsum("bhdk,bhk->bhd", Q, torch.einsum("bhdk,bhd->bhk", Q, kq))
    return r.norm(dim=-1)


def keys_tap(m, X, cp, tap, src=None):
    conv = m.k_conv1d
    W = conv.weight[:, 0, :].float()                                  # [C,K]; column K-1 = the current token
    K = W.shape[1]
    Pj = m.k_proj(X).float()                                          # [B,T,C]
    B = X.shape[0]
    cp = torch.as_tensor(cp, device=X.device).long()
    ar = torch.arange(B, device=X.device)[:, None]
    y = 0
    for i in range(K):
        pp = cp - (K - 1) + i
        row = Pj[ar, pp.clamp(min=0)] * (pp >= 0)[..., None]
        if tap is not None and i == K - 1 + tap:
            if src is None:
                continue
            row = Pj[ar, torch.as_tensor(src, device=X.device).long()]
        y = y + row * W[:, i]
    if conv.bias is not None:
        y = y + conv.bias.float()
    act = getattr(conv, "activation", None)
    if act in ("silu", "swish"):
        y = F.silu(y)
    elif act is not None:
        raise NotImplementedError(act)
    return y.view(B, cp.shape[1], -1, m.head_k_dim)


@contextlib.contextmanager
def onorm_out(module, t):
    rec = {}

    def f(mod, a, out):
        o = out[0] if isinstance(out, tuple) else out
        assert o.dim() == 4, o.shape
        rec["o"] = o[:, t].detach().float().clone()
    h = module.o_norm.register_forward_hook(f)
    try:
        yield rec
    finally:
        h.remove()
