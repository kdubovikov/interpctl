"""The exact RWKV-7 readout, including the per-token bonus term.

fla's RWKV7Attention computes, per token t and head h (fla/layers/rwkv7.py, fla/ops/rwkv7/gate_output_correction.py):

    o_t      = S_t^T r_t                                   (the kernel output; xarch.canon_x: q = r, scale 1)
    pre_t,h  = GroupNorm_h(o_t,h) + (sum_i r_t,h,i k_t,h,i r_k,h,i) v_t,h        (the bonus: the token's own k, v)
    out_t    = o_proj(pre_t * g_t),  g_t = g_lora(x_t + (x_{t-1} - x_t) * x_g)

xarch.rwkv7_readout omits the bonus (its docstring says so); `readout` here is the full map. GroupNorm has one group
per head, so `pre` is defined per head and a per-head replacement of `pre` is a complete head-output patch.

`override(model, r=, pre=, record=)` is a context manager that wraps the layer module's `gate_output_correction`:
  r      {l: (pos [B,P], val [B,P,H,dk], heads)}  the r used by the bonus term (pair it with a kernel `r` override
                                                   through resid.kernel to patch the whole query of a head);
  pre    {l: (pos, val [B,P,H,dv], heads)}         replaces pre_t (= the head's full output before the gate);
  record {l: pos}                                  rec[l] = pre at pos, [B,P,H,dv] (after any override).
Layers not named are computed by the original (Triton) function, so the context is an exact identity there; named
layers use the reference formula in torch.

`key_shift_ablated(m, x, pos, drop_prev=True)`: the write key k (kernel argument, after fused_k) of layer m at pos
recomputed from the layer input x, with the previous-token part of k's token-shift mix removed
(x_k-mix x + (x_{t-1} - x) * x_k  ->  x * (1 - x_k)): the RWKV-7 analogue of zeroing a conv tap.
gdn.py / xarch.py are imported, not modified.
"""
from __future__ import annotations
import contextlib
import sys

import torch
import torch.nn.functional as F

from . import gdn


def bonus(r, k, v, r_k):
    """(r . k . r_k) v per head: r, k [..., H, dk], v [..., H, dv], r_k [H, dk] -> [..., H, dv] (fp32)."""
    return (r.float() * k.float() * r_k.float()).sum(-1, keepdim=True) * v.float()


def gate(m, x):
    """g [B,T,H*dv] from the layer input x [B,T,D] (token shift + x_g mix + g_lora)."""
    prev = F.pad(x, (0, 0, 1, 0))[:, :-1]
    return m.g_lora(x + (prev - x) * m.x_g.view(1, 1, -1).to(x.dtype))


def pre_gate(m, o, r, k, v):
    """o [B,H,dv] kernel output at one position, r/k [B,H,dk], v [B,H,dv] kernel args there -> pre [B,H,dv] fp32."""
    B, H, dv = o.shape
    dt = m.o_proj.weight.dtype
    y = m.g_norm(o.reshape(B, H * dv).to(dt)).reshape(B, H, dv).float()
    return y + bonus(r, k, v, m.r_k)


def readout(m, o, x, t, r, k, v, pre=None):
    """The layer's output at position t [B,D] from the kernel output o [B,H,dv] at t, the layer input x [B,T,D], and
    the kernel args r, k [B,H,dk], v [B,H,dv] at t. `pre` (optional [B,H,dv]) replaces the computed pre-gate."""
    p = pre_gate(m, o, r, k, v) if pre is None else pre.float()
    g = gate(m, x)[:, t].float()
    dt = m.o_proj.weight.dtype
    return m.o_proj((p.reshape(p.shape[0], -1) * g).to(dt)).float()


def key_shift_ablated(m, x, pos, drop_prev=True):
    """Write key k [B,P,H,dk] (as passed to the kernel) at positions pos [B,P] from the layer input x [B,T,D];
    drop_prev removes the previous-token term of the k mix (and only of the k mix; a's own mix is untouched)."""
    B = x.shape[0]
    ar = torch.arange(B, device=x.device)[:, None]
    prev = F.pad(x, (0, 0, 1, 0))[:, :-1]
    xc, xp = x[ar, pos], prev[ar, pos]
    xk = xc * (1 - m.x_k.view(1, 1, -1)) if drop_prev else xc + (xp - xc) * m.x_k.view(1, 1, -1)
    xa = xc + (xp - xc) * m.x_a.view(1, 1, -1)
    k = m.k_proj(xk)
    a = m.a_lora(xa).sigmoid()
    k = k * (1 + (a - 1) * m.k_a.view(1, 1, -1))
    return k.view(B, pos.shape[1], -1, m.head_dim)


def _put(x, pos, val, heads):
    B = x.shape[0]
    pos = torch.as_tensor(pos, device=x.device).long()
    r = torch.arange(B, device=x.device)[:, None].expand_as(pos)
    y = x.clone()
    v = val.to(y.dtype)
    if heads is None:
        y[r, pos] = v
    else:
        hh = torch.as_tensor(heads, device=x.device).long()
        sel = y[r, pos]
        sel[:, :, hh] = v[:, :, hh]
        y[r, pos] = sel
    return y


@contextlib.contextmanager
def override(model, r=None, pre=None, record=None):
    """See module docstring. Yields rec {l: [B,P,H,dv]}."""
    r, pre, record, rec = r or {}, pre or {}, record or {}, {}
    layers = {l: m for l, m in gdn.gdn_layers(model).items() if type(m).__name__.endswith("RWKV7Attention")}
    if not layers or not (r or pre or record):
        yield rec
        return
    mod = sys.modules[type(next(iter(layers.values()))).__module__]
    orig = mod.gate_output_correction
    cur = {"l": None}

    def hook(m, a, kw):
        cur["l"] = m.layer_idx

    def f(o, rr, k, r_k, v, g):
        l = cur["l"]
        if l not in r and l not in pre and l not in record:
            return orig(o, rr, k, r_k, v, g)
        if l in r:
            rr = _put(rr, *r[l])
        p = o.float().view(v.shape) + bonus(rr, k, v, r_k)            # [B,T,H,dv]
        if l in pre:
            p = _put(p, *pre[l])
        if l in record:
            pos = torch.as_tensor(record[l], device=p.device).long()
            rec[l] = p[torch.arange(p.shape[0], device=p.device)[:, None].expand_as(pos), pos].detach().clone()
        return (p.reshape(o.shape) * g.float()).to(o.dtype)

    hs = [m.register_forward_pre_hook(hook, with_kwargs=True) for m in layers.values()]
    mod.gate_output_correction = f
    try:
        yield rec
    finally:
        mod.gate_output_correction = orig
        for h in hs:
            h.remove()
