"""Gated DeltaNet state access for HF Qwen3-Next / Qwen3.5 / Olmo-Hybrid models and fla-native GatedDeltaNet /
DeltaNet models (fla.layers): capture, replay, read, write.

The layers compute the delta rule in a module-level function looked up at call time (HF: `torch_chunk_gated_delta_rule`,
the fla kernel when installed, else a torch fallback; fla: `chunk_*` / `fused_recurrent_*` in `fla.layers.*`, see KERNELS).
`hooked()` swaps those functions for a wrapper, so every layer's (q, k, v, g, beta) can be captured and its state
edited at any position, with no change to the model code. Captured args are canonical (the HF convention): g is the
log decay (0 for plain DeltaNet), beta is post-sigmoid; fla's in-kernel gate/sigmoid are applied by the wrapper. The recurrence (per head, keys/queries L2-normalised, queries scaled by 1/sqrt(d_k)):

    S_t = a_t (I - b_t k_t k_t^T) S_{t-1} + b_t k_t v_t^T,   o_t = S_t^T q_t,   a_t = exp(g_t)

mode="linear" replaces it with gated linear attention without the erase term, S_t = a_t S_{t-1} + b_t k_t v_t^T
(the E0 control); the model must then also be trained with mode="linear".
"""
from __future__ import annotations
import contextlib
import functools
import inspect
import os
import sys
import torch
import torch.nn.functional as F


# kernel-function names the layer modules look up at call time (HF families; fla.layers.gated_deltanet / delta_net)
KERNELS = ("torch_chunk_gated_delta_rule", "chunk_gated_delta_rule", "fused_recurrent_gated_delta_rule",
           "chunk_delta_rule", "fused_recurrent_delta_rule",
           # other linear-attention families (fla.layers.rwkv7 / gla): captured raw, replayed by xarch.py
           "chunk_rwkv7", "fused_mul_recurrent_rwkv7", "chunk_gla", "fused_chunk_gla", "fused_recurrent_gla")
LAYER_CLASSES = ("DeltaNet", "RWKV7Attention", "GatedLinearAttention")   # class-name suffixes gdn_layers() hooks
SEQ_ARGS = ("q", "k", "v", "r", "g", "beta", "gk", "gv", "w", "a", "b", "kk")   # per-token kernel args (split at p)


def l2norm(x, eps=1e-6):
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


def gdn_layers(model) -> dict[int, torch.nn.Module]:
    """layer index -> the (Gated)DeltaNet module of that layer."""
    return {m.layer_idx: m for m in model.modules() if type(m).__name__.endswith(LAYER_CLASSES)}


def prep(q, k, v, g, beta):
    """Raw kernel args [B,T,H,*] -> fp32 [B,H,T,*] with the kernel's normalisation applied."""
    q, k, v = (x.transpose(1, 2).float() for x in (q, k, v))
    if q.shape[1] < v.shape[1]:                 # grouped value heads (fla GVA): value head h reads q/k head h // r
        q, k = (x.repeat_interleave(v.shape[1] // q.shape[1], 1) for x in (q, k))
    q, k = l2norm(q), l2norm(k)
    return q / q.shape[-1] ** 0.5, k, v, g.transpose(1, 2).float(), beta.transpose(1, 2).float()


def recur(q, k, v, g, beta, initial_state=None, erase=True, positions=()):
    """Sequential reference recurrence on prepped tensors. Returns o [B,H,T,dv], final S, {t: S_t} for t in positions."""
    B, H, T, dk = k.shape
    S = torch.zeros(B, H, dk, v.shape[-1], device=v.device) if initial_state is None else initial_state.float()
    o, kept = [], {}
    for t in range(T):
        kt, vt, bt = k[:, :, t], v[:, :, t], beta[:, :, t, None]
        S = S * g[:, :, t].exp()[..., None, None]
        w = (vt - torch.einsum("bhk,bhkv->bhv", kt, S)) if erase else vt
        S = S + kt[..., :, None] * (bt * w)[..., None, :]
        o.append(torch.einsum("bhk,bhkv->bhv", q[:, :, t], S))
        if t in positions:
            kept[t] = S.clone()
    return torch.stack(o, 2), S, kept


def linear_rule(q, k, v, g, beta, initial_state=None, output_final_state=False, **kw):
    """Drop-in for torch_chunk_gated_delta_rule without the erase term (differentiable, sequential)."""
    o, S, _ = recur(*prep(q, k, v, g, beta), initial_state=initial_state, erase=False)
    return o.transpose(1, 2).to(q.dtype), (S if output_final_state else None)


def flat(b):
    """BoundArguments of a kernel call -> {name: value}, q/k/v under "q"/"k"/"v" whatever the kernel calls them."""
    a = dict(b.arguments)
    for n, prm in b.signature.parameters.items():
        if prm.kind == prm.VAR_KEYWORD:
            a.update(a.pop(n, {}))
    return {**a, **dict(zip("qkv", (a[n] for n in list(b.signature.parameters)[:3])))}


def canon(a):
    """Flat kernel args -> canonical (q, k, v, g, beta): g log decay [B,T,H] (0 without a gate), beta post-sigmoid."""
    q, k, v, beta, g = a["q"], a["k"], a["v"], a["beta"], a.get("g")
    assert a.get("use_qk_l2norm_in_kernel") and a.get("scale") is None and a.get("cu_seqlens") is None, \
        "replay assumes in-kernel q/k l2norm, scale 1/sqrt(dk), no varlen"
    if a.get("use_beta_sigmoid_in_kernel"):
        beta = beta.float().sigmoid() * (2 if a.get("allow_neg_eigval") else 1)
    if g is None:
        g = torch.zeros(v.shape[:3], device=v.device)
    elif a.get("use_gate_in_kernel"):
        g = -a["A_log"].float().exp() * F.softplus(g.float() + (0 if a.get("dt_bias") is None else a["dt_bias"].float()))
    return q, k, v, g, beta


def torch_reference():
    """transformers' torch chunked delta rule (Qwen3-Next; fp32, exact up to fp32 rounding, differentiable). Its hub
    decorator resolves to fla's kernel when fla is installed; unwrap() returns the torch function itself. Checked: the
    unwrapped function must be the one defined in transformers' modeling file (no __wrapped__ left, code in that file),
    else the 'reference' could silently be fla's chunk kernel again."""
    from transformers.models.qwen3_next import modeling_qwen3_next as mq

    fn = inspect.unwrap(mq.torch_chunk_gated_delta_rule)
    code = getattr(fn, "__code__", None)
    if (getattr(fn, "__wrapped__", None) is not None or code is None or code.co_name != "torch_chunk_gated_delta_rule"
            or os.path.realpath(code.co_filename) != os.path.realpath(mq.__file__)):
        where = f"{getattr(fn, '__module__', '?')}.{getattr(fn, '__qualname__', fn)}" + (f" in {code.co_filename}" if code else "")
        raise RuntimeError(f"gdn.torch_reference: unwrapping transformers' torch_chunk_gated_delta_rule gave {where}, not the "
                           f"pure-torch function in {mq.__file__}; this transformers version wraps it differently (hub kernel "
                           f"dispatch), so the 'reference' delta rule could be fla's kernel. Update gdn.torch_reference")
    return fn


def ref_call(sig, *args, **kw):
    """A call of an fla delta-rule kernel with signature `sig`, computed by torch_reference(): fla's in-kernel gate,
    beta sigmoid and GVA head mapping applied by canon / repeat_interleave, the state transposed when fla stores it
    [dv, dk] (state_v_first). Returns (o in q's dtype, final state or None) as the kernel does."""
    a = flat(sig.bind(*args, **kw))
    q, k, v, g, beta = canon(a)
    if q.shape[2] < v.shape[2]:                  # GVA: value head h reads q/k head h // r (as prep)
        q, k = (x.repeat_interleave(v.shape[2] // q.shape[2], 2) for x in (q, k))
    vf, S0 = a.get("state_v_first", False), a.get("initial_state")
    o, S = torch_reference()(q, k, v, g, beta, initial_state=None if S0 is None else (S0.transpose(-1, -2) if vf else S0).float(),
                             output_final_state=bool(a.get("output_final_state")), use_qk_l2norm_in_kernel=True)
    if S is not None and vf:
        S = S.transpose(-1, -2).contiguous()
    return o.to(a["q"].dtype), S


GRAD_REF = {"depth": 0}   # > 0 inside reference_under_grad(): fla GDN chunk calls run ref_call


def install_grad_ref(mod, name="chunk_gated_delta_rule"):
    """Point `mod.<name>` (fla.layers.gated_deltanet's chunk kernel: the layer calls it whenever grad is enabled) at a
    function that runs the fla kernel, or ref_call inside reference_under_grad(). Installed at load, beneath the lab's
    kernel dispatcher (ops_state), so kernel interventions and captures act on either. Idempotent."""
    orig = getattr(mod, name, None)
    if orig is None or getattr(orig, "_grad_ref", False):
        return
    sig = inspect.signature(orig)

    @functools.wraps(orig)
    def rule(*args, **kw):
        return ref_call(sig, *args, **kw) if GRAD_REF["depth"] else orig(*args, **kw)
    rule._grad_ref = True
    setattr(mod, name, rule)


@contextlib.contextmanager
def reference_under_grad():
    """Within the block, fla GDN chunk calls (install_grad_ref) run the torch reference: fla's chunk backward needs
    more shared memory than an A100 has at head_dim 256."""
    GRAD_REF["depth"] += 1
    try:
        yield
    finally:
        GRAD_REF["depth"] -= 1


@contextlib.contextmanager
def hooked(model, capture=(), writes=None, mode="delta"):
    """Within the block, forwards of `model` record `got[l] = {"args": (q,k,v,g,beta), "x": layer input,
    "o": kernel output}` for l in `capture`, and apply `writes[l] = [(p, fn)]`: the state after the first p tokens is
    replaced by fn(S) (S fp32, [B,H,dk,dv]) before token p is processed. Yields `got`. No cache use (call the model
    with use_cache=False)."""
    layers = gdn_layers(model)
    mod = sys.modules[type(next(iter(layers.values()))).__module__]
    origs = {n: getattr(mod, n) for n in KERNELS if hasattr(mod, n)}
    assert mode == "delta" or set(origs) == {"torch_chunk_gated_delta_rule"}, "mode='linear' is HF-only"
    writes, got, cur = writes or {}, {}, {"l": None}

    def pre(m, args, kwargs):
        cur["l"] = m.layer_idx
        if m.layer_idx in capture:
            got.setdefault(m.layer_idx, {})["x"] = (args[0] if args else kwargs["hidden_states"]).detach()

    def wrap(orig, name=None):
        sig = inspect.signature(orig)
        base = orig if mode == "delta" else lambda *ar, **kw: linear_rule(
            *canon(flat(sig.bind(*ar, **kw))), initial_state=kw.get("initial_state"), output_final_state=True)
        pos = list(sig.parameters)[:3]             # q, k, v under the kernel's own names

        def rule(*args, **kw):
            b = sig.bind(*args, **kw)
            a, l = flat(b), cur["l"]

            def call(**upd):                       # the original call with some arguments replaced
                bb = sig.bind(*args, **kw)
                bb.arguments.update(upd)
                return base(*bb.args, **bb.kwargs)
            if l in capture:
                if "beta" in a:                    # delta-rule kernels: canonical (q, k, v, g, beta)
                    got[l]["args"] = tuple(x.detach() for x in canon(a))
                raw = dict(b.arguments)            # flat() without the q/k/v aliases (rwkv7: r, w, k, v, ...)
                for n, prm in b.signature.parameters.items():
                    if prm.kind == prm.VAR_KEYWORD:
                        raw.update(raw.pop(n, {}))
                got[l]["kw"] = {n: x.detach() for n, x in raw.items() if torch.is_tensor(x)}   # raw names, any family
                got[l]["kernel"], got[l]["scale"] = name or orig.__name__, raw.get("scale")
            if not writes.get(l):
                o, S = base(*args, **kw)
                if l in capture:
                    got[l]["o"] = o.detach()
                return o, S
            q, v = a["q"], a["v"]
            vf = a.get("state_v_first", False)     # fla: state stored [dv, dk]
            outs, S, p0 = [], a.get("initial_state"), 0
            for p, fn in sorted(writes[l], key=lambda w: w[0]) + [(q.shape[1], None)]:
                if p > p0:
                    seg = {n: b.arguments[n][:, p0:p] for n in dict.fromkeys(pos + ["g", "beta"] + list(SEQ_ARGS))
                           if torch.is_tensor(b.arguments.get(n)) and b.arguments[n].dim() >= 3
                           and b.arguments[n].shape[1] == q.shape[1]}
                    o, S = call(**seg, initial_state=S, output_final_state=True)
                    outs.append(o)
                if fn is not None:
                    if S is None:
                        S = torch.zeros(q.shape[0], v.shape[2], q.shape[-1], v.shape[-1], device=v.device)
                        S = S.transpose(-1, -2) if vf else S
                    S2 = fn(S.float().transpose(-1, -2) if vf else S.float())
                    S = (S2.transpose(-1, -2) if vf else S2).to(S.dtype).contiguous()
                p0 = p
            o = torch.cat(outs, 1)
            if l in capture:
                got[l]["o"] = o.detach()
            return o, (S if a.get("output_final_state") else None)
        return rule

    hs = [m.register_forward_pre_hook(pre, with_kwargs=True) for m in layers.values()]
    for n, f in origs.items():
        setattr(mod, n, wrap(f, n))
    try:
        yield got
    finally:
        for n, f in origs.items():
            setattr(mod, n, f)
        for h in hs:
            h.remove()


def states(got_l, positions, erase=True):
    """Exact fp32 replay of one captured layer: {t: S_t} (state after token t), S_t [B,H,dk,dv]."""
    return recur(*prep(*got_l["args"]), erase=erase, positions=set(positions))[2]


def gate_z(m, x):
    """The output gate z [B,T,H,dv] of the layer module m for layer input x (Qwen3-Next fused, Qwen3.5 split, fla
    g_proj; None for an fla layer with use_gate=False)."""
    if hasattr(m, "use_gate"):
        return m.g_proj(x).reshape(*x.shape[:2], -1, m.head_v_dim) if m.use_gate else None
    if hasattr(m, "g_proj"):                    # Olmo-Hybrid: dedicated g_proj
        return m.g_proj(x).reshape(*x.shape[:2], -1, m.head_v_dim)
    if hasattr(m, "in_proj_z"):
        return m.in_proj_z(x).reshape(*x.shape[:2], -1, m.head_v_dim)
    return m.fix_query_key_value_ordering(m.in_proj_qkvz(x), m.in_proj_ba(x))[3]


def readout(m, o, z):
    """Head outputs o [B,H,dv] (fp32) with gate z [B,H,dv] -> the layer's residual contribution [B,d]."""
    if hasattr(m, "o_proj"):                    # fla: o_norm (gated or plain RMSNorm), o_proj
        dt = m.o_proj.weight.dtype
        y = m.o_norm(o.to(dt)) if z is None else m.o_norm(o.to(dt), z)
        return m.o_proj(y.to(dt).reshape(o.shape[0], -1))
    y = m.norm(o.to(z.dtype).reshape(-1, o.shape[-1]), z.reshape(-1, z.shape[-1]))
    return m.out_proj(y.reshape(o.shape[0], -1))


def implicit_attn(got_l, t, erase=True):
    """Row t of the delta-rule implicit attention matrix: a [B,H,t+1] with o_t = sum_j a[...,j] v_j exactly.
    a_{t,j} = b_j <k_j, r_j>,  r_t = q_t,  r_{j-1} = A_j r_j,  A_j = a_j (I - b_j k_j k_j^T) (or a_j I without erase)."""
    q, k, v, g, beta = prep(*got_l["args"])
    r, a = q[:, :, t], []
    for j in range(t, -1, -1):
        kj, bj = k[:, :, j], beta[:, :, j]
        a.append(bj * (kj * r).sum(-1))
        if erase:
            r = r - bj[..., None] * kj * (kj * r).sum(-1, keepdim=True)
        r = r * g[:, :, j].exp()[..., None]
    return torch.stack(a[::-1], -1)
