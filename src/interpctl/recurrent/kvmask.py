"""KV-level edits of a softmax-attention LM, the transformer
analogue of the delta-rule post-pair removal (W1), the q_t / o_t patches (T1) and the value swap (X2b).

The attention module must call a module-level `flash_attn_func(q, k, v, causal=True, window_size=...)` with
[B, T, H, D] post-rotary q, k and v (fla's `fla.layers.attn.Attention` does; flash-attn may be absent, so this
module is also the SDPA replacement) and carry `layer_idx`. `install(attn_module_cls_module)` replaces that function
with `attend`, an explicit fp32 softmax attention that reads the global edit spec; `track(model)` records which layer is
running. With an empty spec `attend` is plain causal attention (it never takes another code path for "clean", so an
identity edit is bit-identical to clean, not merely close).

Edit spec (entered with `edit(...)`, all per layer index l; `pos` tensors are [B, P] long, -1 = unused slot):
  mask={l: [(kpos, P, heads), ...]}   key positions kpos [B, K] are removed from the softmax of every query position
                                      q >= P[b] ([B] long), in `heads` (None = all). Logits -> -inf before the softmax:
                                      the remaining keys renormalise exactly as if the masked keys had never been
                                      written ("post-pair removal" with P = p_end; "@t" variants with P = t). A query
                                      row with every key masked returns 0 (= that head's read removed).
  args={l: {"q"|"k"|"v": (pos, val [B, P, H, D], heads)}}   override post-rotary q / k (rotation is position-only,
                                      so a donor value from the same position is exact) or v at positions and heads.
  out={l: (pos, val [B, P, H, D], heads)}   override the per-head attention output o (before o_proj).
  capture={l: {"pos": [B, P], "what": ("p", "o", "q", "k", "v")}}   records, after edits, the attention
                                      probabilities at the query rows pos ([B, H, P, T]) and q / k / v / o at pos
                                      ([B, P, H, D]) into CAP[l].
"""
from __future__ import annotations
import contextlib
import math

import torch

CUR = {"l": None}
SPEC = {"mask": {}, "args": {}, "out": {}, "capture": {}}
CAP = {}


def _rows(pos, B, dev):
    pos = torch.as_tensor(pos, device=dev).long()
    if pos.dim() == 1:
        pos = pos[:, None]
    return torch.arange(B, device=dev)[:, None].expand_as(pos), pos


def _put(x, pos, val, heads):
    """x [B,T,H,D]; rows with pos -1 are left alone."""
    B = x.shape[0]
    r, p = _rows(pos, B, x.device)
    ok = p >= 0
    r, p = r[ok], p[ok]
    v = val.to(x.device, x.dtype)[ok]                              # [n,H,D]
    y = x.clone()
    if heads is None:
        y[r, p] = v
    else:
        hh = torch.as_tensor(heads, device=x.device).long()
        sel = y[r, p]
        sel[:, hh] = v[:, hh]
        y[r, p] = sel
    return y


def _get(x, pos):
    r, p = _rows(pos, x.shape[0], x.device)
    return x[r, p.clamp(min=0)]


def blocked(ops, B, H, T, dev):
    """[B,H,T,T] bool: True where query row q may not read key column k (the mask ops of one layer)."""
    m = torch.zeros(B, H, T, T, dtype=torch.bool, device=dev)
    ar = torch.arange(T, device=dev)
    for kpos, P, heads in ops:
        kpos = torch.as_tensor(kpos, device=dev).long()
        if kpos.dim() == 1:
            kpos = kpos[:, None]
        kcol = torch.zeros(B, T + 1, dtype=torch.bool, device=dev)
        kcol.scatter_(1, torch.where(kpos >= 0, kpos, torch.full_like(kpos, T)), True)
        kcol = kcol[:, :T]                                          # [B,T] keys removed
        qrow = ar[None, :] >= torch.as_tensor(P, device=dev).long().view(-1, 1)   # [B,T]
        mm = qrow[:, :, None] & kcol[:, None, :]                    # [B,Tq,Tk]
        hm = torch.ones(H, dtype=torch.bool, device=dev) if heads is None else \
            torch.zeros(H, dtype=torch.bool, device=dev).index_fill_(0, torch.as_tensor(heads, device=dev).long(), True)
        m |= mm[:, None] & hm[None, :, None, None]
    return m


def attend(q, k, v, causal=True, window_size=(-1, -1), **kw):
    """flash_attn_func replacement: q, k, v [B,T,H,D] (k / v may have fewer heads: GQA), causal, full window."""
    assert causal and tuple(window_size) == (-1, -1) and not kw.get("softmax_scale"), (causal, window_size, kw)
    l = CUR["l"]
    a = SPEC["args"].get(l, {})
    if "q" in a:
        q = _put(q, *a["q"])
    r = q.shape[2] // k.shape[2]
    if r > 1:
        k, v = k.repeat_interleave(r, 2), v.repeat_interleave(r, 2)
    if "k" in a:
        k = _put(k, *a["k"])
    if "v" in a:
        v = _put(v, *a["v"])
    B, T, H, D = q.shape
    qf, kf, vf = (x.float().transpose(1, 2) for x in (q, k, v))     # [B,H,T,D]
    s = torch.matmul(qf, kf.transpose(-1, -2)) / math.sqrt(D)
    bad = torch.ones(T, T, dtype=torch.bool, device=q.device).triu(1)[None, None]
    ops = SPEC["mask"].get(l)
    if ops:
        bad = bad | blocked(ops, B, H, T, q.device)
    s = s.masked_fill(bad, float("-inf"))
    p = torch.softmax(s, -1)
    if ops:
        p = torch.nan_to_num(p, nan=0.0)                           # fully masked rows read nothing
    o = torch.matmul(p, vf).transpose(1, 2).to(q.dtype)             # [B,T,H,D]
    if l in SPEC["out"]:
        o = _put(o, *SPEC["out"][l])
    c = SPEC["capture"].get(l)
    if c is not None:
        pos, what = c["pos"], c.get("what", ("p",))
        rec = {}
        if "p" in what:
            r_, p_ = _rows(pos, B, q.device)
            rec["p"] = p.permute(0, 2, 1, 3)[r_, p_.clamp(min=0)].transpose(1, 2).detach().clone()   # [B,H,P,T]
        for n, x in (("q", q), ("k", k), ("v", v), ("o", o)):
            if n in what:
                rec[n] = _get(x, pos).detach().clone()
        CAP[l] = rec
    return o.contiguous()


def install(module):
    """Replace module.flash_attn_func (e.g. fla.layers.attn) by `attend`; returns the original (may be None)."""
    orig = getattr(module, "flash_attn_func", None)
    module.flash_attn_func = attend
    return orig


def attn_modules(model):
    return {m.layer_idx: m for m in model.modules() if hasattr(m, "layer_idx") and hasattr(m, "q_proj")
            and hasattr(m, "o_proj")}


def track(model):
    """Forward pre-hooks that set CUR['l'] to the running attention layer; returns the hook handles."""
    return [m.register_forward_pre_hook(lambda m, a, kw: CUR.__setitem__("l", m.layer_idx), with_kwargs=True)
            for m in attn_modules(model).values()]


@contextlib.contextmanager
def edit(mask=None, args=None, out=None, capture=None):
    SPEC.update(mask=mask or {}, args=args or {}, out=out or {}, capture=capture or {})
    CAP.clear()
    try:
        yield CAP
    finally:
        SPEC.update(mask={}, args={}, out={}, capture={})
