"""Replay of other linear-attention families captured by gdn.hooked.

gdn.hooked already captures, splits and writes the state of any fla kernel in gdn.KERNELS (it stores the raw kernel
arguments as got[l]["kw"]); this module only adds the reference recurrence for families whose transition is not the
scalar-gated delta rule. All of them are one diagonal-plus-low-rank (DPLR) recurrence, per head, state S [dk, dv]:

    S_t = diag(d_t) S_{t-1} + u_t (w_t^T S_{t-1}) + k_t v_t^T,     o_t = S_t^T q_t

  Gated DeltaNet / DeltaNet  d = e^g 1,  u = -e^g b k^,  w = k^,  k = b k^,   q = q^ / sqrt(dk)   (gdn.prep)
  RWKV-7 (fla rwkv7)         d = e^w,    u = kk * a,     w = -kk,  k = k,     q = r (scale 1)
                             (chunk_rwkv7 / dplr args: u = b, w = a;  fused_mul_recurrent_rwkv7: kk, a as above)
  GLA (fla gla)              d = e^gk,   u = w = 0 (no erase),     k = k,     q = q * scale (default dk^-1/2)

exact_kernels() points fla's RWKV-7 chunk kernel at its exact fused-recurrent DPLR kernel (the layer picks chunk for
T >= 64 regardless of `mode`; chunk is inexact and does not compile on MI210); GLA only needs layer.mode =
"fused_recurrent".
"""
from __future__ import annotations
import sys

import torch

from . import gdn


class DArgs(tuple):
    """Stand-in got[l]["args"] for a DPLR layer (install()): (r, kappa, v, 0, 1) so gdn.prep yields the query, the
    layer's own (erase / read) key and the value; .src = {"kw", "kernel", "scale"} of the captured layer (not the layer
    dict itself: a reference cycle would keep its GPU tensors alive until a gc pass)."""
    src = None


def canon_x(got_l):
    """Captured layer -> fp32 (q, k, v, d, u, w), each [B,H,T,*]."""
    if "args" in got_l and not isinstance(got_l["args"], DArgs):   # delta rule, via the existing canonical form
        q, k, v, g, b = gdn.prep(*got_l["args"])
        e = g.exp()[..., None]
        return q, b[..., None] * k, v, e.expand_as(k), -e * b[..., None] * k, k
    a = {n: x.float() for n, x in got_l["kw"].items()}
    t = lambda x: x.transpose(1, 2)  # noqa: E731
    name = got_l["kernel"]
    if "rwkv7" in name:
        sc = 1.0 if got_l.get("scale") is None else got_l["scale"]
        u, w = (a["kk"] * a["a"], -a["kk"]) if "kk" in a else (a["b"], a["a"])
        return t(a["r"]) * sc, t(a["k"]), t(a["v"]), t(a["w"]).exp(), t(u), t(w)
    if "gla" in name:
        gk = a.get("gk", a.get("g"))
        q = t(a["q"])
        sc = q.shape[-1] ** -0.5 if got_l.get("scale") is None else got_l["scale"]
        return q * sc, t(a["k"]), t(a["v"]), t(gk).exp(), torch.zeros_like(q), torch.zeros_like(q)
    raise NotImplementedError(name)


def recur_x(q, k, v, d, u, w, initial_state=None, positions=()):
    """Sequential DPLR recurrence. Returns o [B,H,T,dv], final S, {t: S_t}."""
    B, H, T, dk = k.shape
    S = torch.zeros(B, H, dk, v.shape[-1], device=v.device) if initial_state is None else initial_state.float()
    o, kept = [], {}
    for i in range(T):
        S = d[:, :, i, :, None] * S + u[:, :, i, :, None] * torch.einsum("bhk,bhkv->bhv", w[:, :, i], S)[..., None, :] \
            + k[:, :, i, :, None] * v[:, :, i, None, :]
        o.append(torch.einsum("bhk,bhkv->bhv", q[:, :, i], S))
        if i in positions:
            kept[i] = S.clone()
    return torch.stack(o, 2), S, kept


def states_x(got_l, positions):
    return recur_x(*canon_x(got_l), positions=set(positions))[2]


def implicit_attn_x(got_l, t):
    """o_t = sum_j a[..., j] v_j exactly: a_{t,j} = <k_j, r_j>, r_t = q_t, r_{j-1} = A_j^T r_j, A_j = diag(d_j) + u_j w_j^T."""
    return _ia(canon_x(got_l), t), canon_x(got_l)[2]


def _ia(c, t):
    q, k, v, d, u, w = c
    r, out = q[:, :, t], []
    for j in range(t, -1, -1):
        out.append((k[:, :, j] * r).sum(-1))
        r = d[:, :, j] * r + w[:, :, j] * (u[:, :, j] * r).sum(-1, keepdim=True)
    return torch.stack(out[::-1], -1)


def exact_kernels():
    """fla.layers.rwkv7.chunk_rwkv7 -> the exact fused-recurrent DPLR kernel (same arguments). Idempotent."""
    mod = sys.modules.get("fla.layers.rwkv7")
    if mod is None or getattr(mod.chunk_rwkv7, "_exact", False):
        return
    from fla.ops.rwkv7 import fused_recurrent_rwkv7

    def chunk_rwkv7(r, w, k, v, a, b, scale=1.0, initial_state=None, output_final_state=False, cu_seqlens=None,
                    **_):
        return fused_recurrent_rwkv7(r, w, k, v, a, b, scale=scale, initial_state=initial_state,
                                     output_final_state=output_final_state, cu_seqlens=cu_seqlens)
    chunk_rwkv7._exact = True
    mod.chunk_rwkv7 = chunk_rwkv7


# ------------------------------------------------------------------- ladder: DPLR versions of the e3 / qe helpers. install(e3, qe) patches the modules at run time; their files and
# their behaviour for delta-rule models are unchanged (the patches only act on layers captured without "args").
def _canon(got_l):
    if "_canon" not in got_l:
        got_l["_canon"] = canon_x(got_l)
    return got_l["_canon"]


def step_x(S, d, u, w, k, v):
    """One DPLR step on S [n,H,dk,dv]; d,u,w,k [n,H,dk], v [n,H,dv]."""
    return d[..., None] * S + u[..., None] * torch.einsum("bhk,bhkv->bhv", w, S)[..., None, :] + k[..., None] * v[..., None, :]


def donor_kvb_x(e3, got_l, items, idx, addr_l, i_of):
    """e3.donor_kvb for DPLR: the address is the per-head (or layer) argmax of |implicit attention| from the read
    position within the window around the donor's value token; returns ({d,u,w,k,v}: [B,H,*], None, None, offsets)."""
    c = _canon(got_l)
    H = c[1].shape[1]
    hh = torch.arange(H, device=c[1].device)
    out, offs = {n: [] for n in "duwkv"}, []
    for r, ii in enumerate(idx):
        it = items[ii]
        jv = it["vpos"][i_of[ii]]
        a = _ia(tuple(x[r:r + 1] for x in c), it[addr_l["read"]])[0].abs()
        win = torch.tensor([jv + w for w in e3.WIN], device=a.device)
        p = win[a[:, win].argmax(-1)] if addr_l["per_head"] else win[a[:, win].sum(0).argmax()].expand(H)
        q, k, v, d, u, w = (x[r] for x in c)
        for n, x in zip("duwkv", (d, u, w, k, v)):
            out[n].append(x[hh, p])
        offs.append((p - jv).tolist())
    return {n: torch.stack(x) for n, x in out.items()}, None, None, offs


def read_vec_x(got_l, t, ts):
    """q_t and r = A_ts^T ... A_t^T q_t (reads the pre-write state S_{ts-1} from t)."""
    q, k, v, d, u, w = _canon(got_l)
    r = q[:, :, t]
    for j in range(t, ts - 1, -1):
        r = d[:, :, j] * r + w[:, :, j] * (u[:, :, j] * r).sum(-1, keepdim=True)
    return q[:, :, t], r


def batch_fn_x(qe, self, l, kind, sel, rv=None):
    """qe.Batch.fn for DPLR layers. kind: w1[_d3|_orth|_rand] (one step at the address) or span[_d3|_orth|_rand]
    (the donor's steps over Q-E's span positions, in order); suffix _nd = no decay (d = 1)."""
    import torch.nn.functional as F
    nd = kind.endswith("_nd")
    kind = kind[:-3] if nd else kind
    assert "@b" not in kind, "beta scaling is not defined for DPLR layers"
    dev = self.rv[l][0].device
    sel_t = torch.as_tensor(sel, device=dev)
    rvl = self.rv[l] if rv is None else rv
    src = "d3" if "_d3" in kind else "d"
    if kind.startswith("w1"):
        K5 = self.kvb[src][l][0]
        d, u, w, k, v = (K5[n][sel_t][:, None] for n in "duwkv")                     # [n,1,H,*]
    else:
        its = self.donors[src]
        rows = [self.idx[s] for s in sel]
        pos = [qe.span_pos(its[i], self.wit[i]["i"], "span") for i in rows]
        J = max(map(len, pos))
        P = torch.tensor([p + [0] * (J - len(p)) for p in pos], device=dev)
        M = torch.tensor([[1.0] * len(p) + [0.0] * (J - len(p)) for p in pos], device=dev)[..., None, None]
        c = _canon(self.got[src][l])
        ar = sel_t[:, None]
        q_, k, v, d, u, w = (x.permute(0, 2, 1, 3)[ar, P] for x in c)                 # [n,J,H,*]
        d, u, k = d * M + (1 - M), u * M, k * M                                       # padded steps = identity
    if nd:
        d = torch.ones_like(d)
    J = d.shape[1]
    if kind.endswith("_orth"):
        q0, r0 = rvl[0][sel_t], rvl[1][sel_t]
        nu, nw, nk = [], [], []
        for j in range(J):
            what = F.normalize(w[:, j], dim=-1)
            new = qe.orth_keys(what, q0, r0, self.gen)
            nu.append((u[:, j] * what).sum(-1, keepdim=True) * new)
            nw.append(w[:, j].norm(dim=-1, keepdim=True) * new)
            nk.append(torch.sign((k[:, j] * what).sum(-1, keepdim=True)) * k[:, j].norm(dim=-1, keepdim=True) * new)
        u, w, k = torch.stack(nu, 1), torch.stack(nw, 1), torch.stack(nk, 1)
    if kind.endswith("_rand"):
        U = F.normalize(torch.randn(k.shape, generator=self.gen).to(k), dim=-1)
        W = F.normalize(torch.randn(v.shape, generator=self.gen).to(v), dim=-1)

        def fr(S):
            Sx, out = S, S
            for j in range(J):
                S2 = step_x(Sx, d[:, j], u[:, j], w[:, j], k[:, j], v[:, j])
                nrm = (S2 - Sx).flatten(2).norm(dim=-1)
                out = out + U[:, j, :, :, None] * W[:, j, :, None, :] * nrm[..., None, None]
                Sx = S2
            return out
        return fr

    def fs(S):
        for j in range(J):
            S = step_x(S, d[:, j], u[:, j], w[:, j], k[:, j], v[:, j])
        return S
    return fs


def rwkv7_gate(m, x):
    """RWKV-7 output gate g [B,T,H,dv] from the layer input x (token shift + x_g mix + g_lora)."""
    prev = torch.nn.functional.pad(x, (0, 0, 1, 0))[:, :-1]
    xg = x + (prev - x) * m.x_g.view(1, 1, -1).to(x.dtype)
    return m.g_lora(xg).reshape(*x.shape[:2], -1, m.head_v_dim)


def rwkv7_readout(m, o, z):
    """Approximate RWKV-7 readout of head outputs o [B,H,dv]: o_proj(GroupNorm(o) * g); omits the per-token bonus
    (r . k r_k) v, so D2 / lens numbers are approximate for RWKV-7."""
    dt = m.o_proj.weight.dtype
    y = m.g_norm(o.reshape(o.shape[0], -1).to(dt))
    return m.o_proj(y * z.reshape(o.shape[0], -1).to(dt))


def install(e3, qe, writes=True):
    """writes=False keeps e3.donor_kvb / qe.Batch.fn on their delta-rule code (E3 family()'s own write section then
    runs a delta-form stand-in on the pseudo-args, not scored). Patch deltarule_e3 / deltarule_qe / gdn for DPLR layers. Captured DPLR layers get pseudo-args (r, kappa, v, 0,
    1) so gdn.prep gives the query, the own key and the value; implicit attention, address, read vector, rank-1 and
    span writes use the DPLR recurrence. Delta-rule layers keep the original code paths."""
    if getattr(e3, "_xarch", False):
        return
    e3._xarch = True
    run0, sub0, ia0, dk0, rv0, fn0 = e3.run, e3.sub, gdn.implicit_attn, e3.donor_kvb, e3.read_vec, qe.Batch.fn
    gz0, ro0 = gdn.gate_z, gdn.readout

    def attach(g):
        if "args" in g or "kw" not in g:
            return
        kw = g["kw"]
        if "rwkv7" not in g["kernel"]:
            raise NotImplementedError(g["kernel"])
        kappa = kw["kk"] if "kk" in kw else -kw["a"]
        B, T, H = kappa.shape[:3]
        z = torch.zeros(B, T, H, device=kappa.device)
        g["args"] = DArgs((kw["r"], kappa, kw["v"], z, z + 1))
        g["args"].src = {"kw": kw, "kernel": g["kernel"], "scale": g.get("scale")}

    def run(hf, items, idx, capture=(), writes=None, states=()):
        lg, got, rec = run0(hf, items, idx, capture=capture, writes=writes, states=states)
        for g in got.values():
            attach(g)
        return lg, got, rec

    def sub(args, r):
        if isinstance(args, DArgs):
            g = args.src
            return {"kw": {n: x[r:r + 1] for n, x in g["kw"].items()}, "kernel": g["kernel"], "scale": g.get("scale")}
        return sub0(args, r)

    def implicit_attn(got_l, t, erase=True):
        if "args" not in got_l and "kw" in got_l:
            return _ia(canon_x(got_l), t)
        return ia0(got_l, t, erase)

    def donor_kvb(got_l, items, idx, addr_l, i_of):
        if isinstance(got_l.get("args"), DArgs):
            return donor_kvb_x(e3, got_l, items, idx, addr_l, i_of)
        return dk0(got_l, items, idx, addr_l, i_of)

    def read_vec(got_l, t, ts):
        return read_vec_x(got_l, t, ts) if isinstance(got_l.get("args"), DArgs) else rv0(got_l, t, ts)

    def fn(self, l, kind, sel, rv=None):
        g = next(iter(self.got.values()))[l]
        return batch_fn_x(qe, self, l, kind, sel, rv) if isinstance(g.get("args"), DArgs) else fn0(self, l, kind, sel, rv)

    def gate_z(m, x):
        return rwkv7_gate(m, x) if type(m).__name__ == "RWKV7Attention" else gz0(m, x)

    def readout(m, o, z):
        return rwkv7_readout(m, o, z) if type(m).__name__ == "RWKV7Attention" else ro0(m, o, z)

    e3.run, e3.sub = run, sub
    if writes:
        e3.donor_kvb, e3.read_vec, qe.Batch.fn = donor_kvb, read_vec, fn
    gdn.implicit_attn, gdn.gate_z, gdn.readout = implicit_attn, gate_z, readout
