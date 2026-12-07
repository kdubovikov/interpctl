"""State-level access to delta-rule / DPLR layers: the per-row kernel dispatcher, kernel interventions and `kernel_sweep`.

At load every module-level kernel function the layer modules look up at call time (recurrent/gdn.KERNELS, HF's
torch_recurrent_gated_delta_rule, RWKV-7's gate_output_correction) is swapped for one wrapper, and each mixer gets a
pre-hook that records the running layer. With no kernel iv, no state write and no capture the wrapper calls the original
function with the original arguments (the clean forward is bit-identical). Otherwise, per batch row:
  1. kernel ivs {"kind": "kernel", "arg": q|k|v|beta, ...} replace the raw argument at (row, positions, heads),
  2. state writes (`self._kwrites[l] = [(row, p, fn)]`: the state after p tokens becomes fn(S) for that row only) split the
     call at the union of the rows' positions,
  3. kernel ivs with arg "o" replace the kernel output (before the layer's output norm / gate),
  4. captures `k:q k:k k:v k:beta k:g k:o k:x` (+ `k:w k:a k:kk k:b` on RWKV-7) are recorded after 1-3: q/k/v/beta raw (as the
     kernel receives them), g the canonical log decay, o the kernel output, x the layer input.
RWKV-7 q is `r`; its bonus term (gate_output_correction) sees the same q / k / v overrides as the kernel.

Item 3 adds, on the same path: state ivs {"kind": "state"} (entries removed from the state, E computed from the live
arguments inside the call), conv_tap ivs (one short-conv tap zeroed, recomputed from the layer input), `state_attn`
(exact implicit attention and per-source DLA), `state_sweep`, `conv_sweep`, and the fla transformer branch: its attention
function (kvmask.attend) is wrapped the same way, kernel q / k / v / o ivs and state ivs (= key masks from the queries >=
P) act per row, and `k:q k:k k:v k:o k:p` are captured
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import sys

import numpy as np
import torch

from . import arch

KSITES = {"delta": ("q", "k", "v", "g", "beta", "o", "x"), "dplr": ("q", "k", "v", "w", "a", "kk", "b", "o", "x"),
          "ssd": ("q", "k", "v", "g", "dt", "o", "x")}  # k:<name> sites state_attn reads
RECURRENT = ("delta", "dplr", "ssd")  # layer kinds with an exact implicit attention (state_attn, attn, head statistics, kernel ivs)

KARGS = ("q", "k", "v", "beta", "o")
_ALIASES = {"q": ("q", "r", "query"), "k": ("k", "key"), "v": ("v", "value"), "beta": ("beta",)}
_SEQ = ("q", "k", "v", "r", "g", "beta", "gk", "gv", "w", "a", "b", "kk")  # per-token kernel arguments (split at p)


def _raw(b):
    """Bound arguments with **kwargs flattened."""
    a = dict(b.arguments)
    for n, p in b.signature.parameters.items():
        if p.kind == p.VAR_KEYWORD:
            a.update(a.pop(n, {}))
    return a


def _put(x, row, pos, hidx, val):
    """x[row, pos, heads] = val in place; val [P, Hs, ...] (or 0)."""
    xr = x[row]
    pos = pos.to(x.device)
    if hidx is None:
        xr[pos] = val if isinstance(val, int) else val.to(x.dtype)
    else:
        xr[pos[:, None], hidx.to(x.device)[None]] = val if isinstance(val, int) else val.to(x.dtype)


class StateOps:
    """Mixin for Engine (see engine.py for helpers: _pos, _forward, _cached, _eval_metric, _resolve_ivs, ...)."""

    # ------------------------------------------------------------------ dispatcher
    def _install_kernels(self):
        """Swap the layer modules' kernel functions for the dispatcher and hook the mixers (idempotent; a no-op for models
        without delta / DPLR layers)."""
        self._remove_kernels()
        self._kspec, self._kwrites, self._kcap, self._kgot, self._kover, self._klayer, self._kx = {}, {}, {}, None, {}, None, {}
        self._own_hooks, self._korig, self._khooks, self._kbonus = set(), [], [], set()
        a = self.arch
        if a.family == "fla_softmax":  # the fla transformer: kvmask.attend behind the same dispatcher (_kv_wrap)
            mod = sys.modules["fla.layers.attn"]
            for l, mix in enumerate(a.mixer):
                h = mix.register_forward_pre_hook(self._k_pre(l), with_kwargs=True)
                self._khooks.append(h)
                self._own_hooks.add(h.id)
            self._korig.append((mod, "flash_attn_func", mod.flash_attn_func))
            mod.flash_attn_func = self._kv_wrap(mod.flash_attn_func)
            return
        if a.family == "hf_mamba2":  # HF Mamba2: the module-level chunk scan (mamba2.hooked's seam), one wrapper for every mixer
            import transformers.models.mamba2.modeling_mamba2 as M2

            for l, mix in enumerate(a.mixer):
                h = mix.register_forward_pre_hook(self._k_pre(l), with_kwargs=True)
                self._khooks.append(h)
                self._own_hooks.add(h.id)
            self._korig.append((M2, "mamba2_chunk_scan", M2.mamba2_chunk_scan))
            M2.mamba2_chunk_scan = self._ssd_wrap(M2.mamba2_chunk_scan)
            return
        soft = [l for l, k in enumerate(a.kind) if k == "softmax"] if a.hybrid else []
        if soft:  # hybrids: the softmax layers' kvmask.attend behind the same dispatcher (fla.layers.attn / arch.flash_attn_func)
            mod = sys.modules["fla.layers.attn"] if a.family.startswith("fla") else arch
            for l in soft:
                h = a.mixer[l].register_forward_pre_hook(self._k_pre(l), with_kwargs=True)
                self._khooks.append(h)
                self._own_hooks.add(h.id)
            self._korig.append((mod, "flash_attn_func", mod.flash_attn_func))
            mod.flash_attn_func = self._kv_wrap(mod.flash_attn_func)
        if not any(k in ("delta", "dplr") for k in a.kind):
            return
        from .recurrent import gdn

        mods = {}
        for l, mix in enumerate(a.mixer):
            if a.kind[l] in ("delta", "dplr"):
                mods[type(mix).__module__] = sys.modules[type(mix).__module__]
                if hasattr(mods[type(mix).__module__], "gate_output_correction"):
                    self._kbonus.add(l)
                h = mix.register_forward_pre_hook(self._k_pre(l), with_kwargs=True)
                self._khooks.append(h)
                self._own_hooks.add(h.id)
        for mod in mods.values():
            for n in (*gdn.KERNELS, "torch_recurrent_gated_delta_rule", "gate_output_correction"):
                f = getattr(mod, n, None)
                if callable(f):
                    self._korig.append((mod, n, f))
                    setattr(mod, n, self._k_wrap(f, n))

    def _remove_kernels(self):
        """Undo _install_kernels (tests compare against the model without the dispatcher)."""
        for mod, n, f in getattr(self, "_korig", []):
            setattr(mod, n, f)
        for h in getattr(self, "_khooks", []):
            h.remove()
        self._korig, self._khooks, self._own_hooks = [], [], set()

    def _k_pre(self, l):
        def pre(mod, args, kwargs):
            self._klayer = l
            x = args[0] if args else kwargs["hidden_states"]
            if "k:x" in self._kcap.get(l, ()):
                self._kput("k:x", l, x)
            if any(iv["kind"] == "conv_tap" for _, iv in self._kspec.get(l, ())):  # live conv taps recompute from this input
                self._kx[l] = x
        return pre

    @contextlib.contextmanager
    def _kernel_capture(self, capture, got):
        """Record the kernel sites of `capture` ({"k:q": [layers], ...}) into `got` while the block runs."""
        cap = {}
        for site, Ls in capture.items():
            if site.startswith("k:"):
                for l in Ls:
                    cap.setdefault(l, []).append(site)
        old = self._kcap, self._kgot
        self._kcap, self._kgot = cap, got
        try:
            yield
        finally:
            self._kcap, self._kgot = old

    @contextlib.contextmanager
    def _kernel_state(self, writes):
        """Within the block, the state after p tokens of layer l becomes fn(S) for batch row `row` (S fp32 [1, H, dk, dv])
        for every (row, p, fn) in writes[l]; the kernel call is split at the union of the positions."""
        old, self._kwrites = self._kwrites, writes
        try:
            yield
        finally:
            self._kwrites = old

    def _k_wrap(self, orig, name):
        sig = inspect.signature(orig)
        names = {a: next((c for c in cs if c in sig.parameters), None) for a, cs in _ALIASES.items()}
        bonus = name == "gate_output_correction"

        @functools.wraps(orig)  # also copies xarch's `_exact` marker: keeps xarch.exact_kernels idempotent and lets arch.grad_kernels swap through the wrapper
        def rule(*args, **kw):
            l = self._klayer
            spec, wr, cap = self._kspec.get(l), self._kwrites.get(l), self._kcap.get(l)
            if l is None or not (spec or wr or cap):
                return orig(*args, **kw)
            b = sig.bind(*args, **kw)
            if bonus:  # the bonus term reads the (overridden) r / k / v of the kernel call just made
                for a, x in self._kover.pop(l, {}).items():
                    b.arguments[names[a]] = x
                return orig(*b.args, **b.kwargs)
            arg = b.arguments
            over = {}
            for row, iv in spec or ():
                a = iv.get("arg")
                if iv["kind"] == "state" or a == "o" or names[a] is None:
                    continue
                if a not in over:
                    over[a] = arg[names[a]] = arg[names[a]].clone()
                val = self._conv_live(l, iv, row) if iv["kind"] == "conv_tap" else iv["val"] if iv["val"] is not None else 0
                _put(over[a], row, iv["pos_t"], iv["hidx"], val)
            if over and l in self._kbonus:  # only RWKV-7's bonus call pops it
                self._kover[l] = {a: x for a, x in over.items() if a in ("q", "k", "v")}
            sw = [(row, iv) for row, iv in spec or () if iv["kind"] == "state"]
            if sw:  # state removals: E from the live arguments (after the overrides above), one write per row
                wr = [*(wr or []), *self._state_writes(self._k_canon(b, names, name), sw)]
            o, S = self._k_call(orig, sig, b, names, wr) if wr else orig(*b.args, **b.kwargs)
            ov = [(row, iv) for row, iv in spec or () if iv.get("arg") == "o"]
            if ov:
                o = o.clone()
            for row, iv in ov:
                _put(o, row, iv["pos_t"], iv["hidx"], iv["val"] if iv["val"] is not None else 0)
            if cap:
                self._k_record(cap, b, names, name, o)
            return o, S
        return rule

    def _k_call(self, orig, sig, b, names, wr):
        """The kernel call split at the rows' write positions (gdn.hooked's loop, per-row state functions)."""
        arg = b.arguments
        q, v = arg[names["q"]], arg[names["v"]]
        T, vf = q.shape[1], _raw(b).get("state_v_first", False)
        want = _raw(b).get("output_final_state", False)
        S, p0, outs = arg.get("initial_state"), 0, []
        for p in sorted({min(max(p, 0), T) for _, p, _ in wr} | {T}):
            if p > p0:
                bb = sig.bind(*b.args, **b.kwargs)
                for n in (*_SEQ, names["q"], names["k"], names["v"]):  # the kernel's own names for q / k / v too
                    x = bb.arguments.get(n)
                    if torch.is_tensor(x) and x.dim() >= 3 and x.shape[1] == T:
                        bb.arguments[n] = x[:, p0:p]
                bb.arguments.update(initial_state=S, output_final_state=True)
                o, S = orig(*bb.args, **bb.kwargs)
                outs.append(o)
            todo = [(row, fn) for row, pp, fn in wr if min(max(pp, 0), T) == p]
            if todo:
                if S is None:
                    S = torch.zeros(q.shape[0], v.shape[2], q.shape[-1], v.shape[-1], device=v.device)
                    S = S.transpose(-1, -2) if vf else S
                Sf = (S.float().transpose(-1, -2) if vf else S.float()).clone()
                for row, fn in todo:
                    Sf[row: row + 1] = fn(Sf[row: row + 1])
                S = (Sf.transpose(-1, -2) if vf else Sf).to(S.dtype).contiguous()
            p0 = p
        return torch.cat(outs, 1), (S if want else None)

    def _k_record(self, cap, b, names, kernel, o):
        a = _raw(b)
        for site in cap:
            n = site[2:]
            if n == "x":
                continue
            if n == "o":
                x = o
            elif n == "g" and names["beta"]:  # canonical log decay (gdn.canon: fla's in-kernel gate applied)
                from .recurrent import gdn

                try:
                    x = gdn.canon({**a, "q": a[names["q"]], "k": a[names["k"]], "v": a[names["v"]]})[3]
                except AssertionError:
                    x = None
            else:
                x = a.get(names[n] if n in names and names[n] else n)
            if torch.is_tensor(x):
                self._kput(site, self._klayer, x)

    def _kput(self, site, l, x):
        """Record a captured kernel site: fp32 on the CPU, or on the device inside _kernel_keep (batched head statistics)."""
        x = x.detach().float()
        self._kgot[site][l] = x if getattr(self, "_kkeep", False) else x.cpu()

    @contextlib.contextmanager
    def _kernel_keep(self):
        """Within the block, kernel captures stay on the device (no per-layer host copies)."""
        old, self._kkeep = getattr(self, "_kkeep", False), True
        try:
            yield
        finally:
            self._kkeep = old

    def _ssd_wrap(self, orig):
        """HF Mamba2's mamba2_chunk_scan(x, dt, A, B, C, chunk_size, D=, dt_bias=, dt_softplus=, dt_limit=, ...) behind the
        dispatcher: kernel ivs q (= C, [B, T, ngroups, N]), k (= B, the write key before the Δ scaling), v (= x, [B, T, H, P])
        replace the raw arguments per row, o the scan output (incl. the D x skip, before the gated norm); captures k:q k:k k:v
        (raw), k:dt (Δ after bias / softplus / clamp, [B, T, H]), k:g (Δ A, the log decay), k:o. Without spec and capture it
        calls `orig` with the original arguments (bit-identical clean forward)."""
        @functools.wraps(orig)
        def scan(hidden_states, dt, A, B, C, *args, **kw):
            l = self._klayer
            spec, cap = self._kspec.get(l), self._kcap.get(l)
            if l is None or not (spec or cap):
                return orig(hidden_states, dt, A, B, C, *args, **kw)
            x = {"q": C, "k": B, "v": hidden_states}
            over = set()
            for row, iv in spec or ():
                a = iv.get("arg")
                if iv["kind"] != "kernel" or a == "o":
                    continue
                if a not in over:
                    over.add(a)
                    x[a] = x[a].clone()
                _put(x[a], row, iv["pos_t"], iv["hidx"], iv["val"] if iv["val"] is not None else 0)
            res = orig(x["v"], dt, A, x["k"], x["q"], *args, **kw)
            fin = isinstance(res, tuple)
            o = res[0] if fin else res
            ov = [(row, iv) for row, iv in spec or () if iv.get("arg") == "o"]
            if ov:
                o = o.clone()
            for row, iv in ov:
                _put(o, row, iv["pos_t"], iv["hidx"], iv["val"] if iv["val"] is not None else 0)
            if cap:
                dtp = dt if kw.get("dt_bias") is None else dt + kw["dt_bias"].to(dt.dtype)
                if kw.get("dt_softplus"):
                    dtp = torch.nn.functional.softplus(dtp)
                lim = kw.get("dt_limit", (0.0, float("inf")))
                dtp = torch.clamp(dtp, min=lim[0], max=lim[1]).float()
                for site, t in (("k:q", x["q"]), ("k:k", x["k"]), ("k:v", x["v"]), ("k:dt", dtp), ("k:g", dtp * A.float()), ("k:o", o)):
                    if site in cap:
                        self._kput(site, l, t)
            return (o, *res[1:]) if fin else o
        return scan

    @staticmethod
    def _lab_error(msg):
        from .engine import LabError

        return LabError(msg)

    # ------------------------------------------------------------------ kernel interventions
    def _kvsoft(self, l):
        """Softmax layer run by kvmask.attend behind the dispatcher (the fla transformer; the softmax layers of a hybrid)."""
        return self.arch.family == "fla_softmax" or (self.arch.kind[l] == "softmax" and self.arch.family != "hf_softmax")

    def _has_kernel(self, l):
        """Layers with kernel arguments the dispatcher can edit: delta / DPLR recurrences and kvmask softmax attention."""
        return self.arch.kind[l] in RECURRENT or self._kvsoft(l)

    def _karg_heads(self, l, arg):
        """Size of the head axis of kernel argument `arg` at layer l (fla GVA: q / k have num_heads, v / o num_v_heads; softmax
        layers: k / v have their KV heads)."""
        nh = self.arch.heads[l][0]
        if self._kvsoft(l):
            return self.arch.kv[l] if arg in ("k", "v") else nh
        mix = self.arch.mixer[l]
        if self.arch.kind[l] == "ssd":  # Mamba2: C / B are per group (ngroups; 1 = one query and one write key shared by every head)
            return mix.n_groups if arg in ("q", "k") else nh
        return mix.num_heads if self.arch.family == "fla_delta" and arg in ("q", "k") else nh

    def _resolve_kernel_iv(self, c, iv):
        """{'kind': 'kernel', 'arg': q|k|v|beta|o, 'layer', 'pos', 'heads': [..]|None, 'src': ctx | 'zero': True | 'value': V}: the
        value is the src context's clean kernel argument at the mapped positions, zero, or a computed tensor V (a saved .npy
        path, e.g. state_attn's array_keys, or a nested list) of shape [positions, heads, dh], [heads, dh] (the same at every
        position) or [dh] (every head and position); heads = the iv's heads (all of the argument's heads if None), dh = the
        argument's head size (beta: no dh axis). E.g. an effective key as an oracle query (arg q, pos t, heads [h]). A value
        already of the full shape [positions, heads, dh] (also a tensor) is used as given, with no reference forward of the
        context (a per-context override over many contexts costs no extra forwards)."""
        l, arg = int(iv["layer"]), iv.get("arg")
        if not 0 <= l < self.L:
            raise self._lab_error(f"kernel iv layer {l} out of range (0..{self.L - 1})")
        if not self._has_kernel(l):
            raise self._lab_error(arch.refusal(self.arch, "kernel iv", "kernel", l))
        if arg not in KARGS or (arg == "beta" and self.arch.kind[l] != "delta"):
            raise self._lab_error(f"kernel arg must be one of {[a for a in KARGS if a != 'beta' or self.arch.kind[l] == 'delta']} "
                                  f"for a {self.arch.kind[l]} layer, got {arg!r}")
        spec = iv.get("pos", "decision")
        pos = self._pos(c, spec)
        heads = iv.get("heads")
        nh = self._karg_heads(l, arg)
        if heads is not None and not all(0 <= int(h) < nh for h in heads):
            raise self._lab_error(f"head out of range for kernel arg {arg!r} at layer {l} ({nh} heads)")
        r = {"kind": "kernel", "site": "kernel", "layer": l, "arg": arg, "pos_t": torch.tensor(pos), "head": None,
             "heads": None if heads is None else [int(h) for h in heads],
             "hidx": None if heads is None else torch.tensor([int(h) for h in heads], device=self.device), "val": None}
        if iv.get("value") is not None:
            r["val"] = self._kernel_value(c, l, arg, pos, r["heads"], iv["value"])
        elif not iv.get("zero"):
            if iv.get("src") is None:
                raise self._lab_error("kernel iv needs src=<context>, zero=true or value=<.npy path | list>")
            src = self._get_ctx(iv["src"])
            spos = self._map_pos(c, src, pos, spec)
            v = self._cached(iv["src"], "k:" + arg, l)[spos]
            r["val"] = (v if heads is None else v[:, r["heads"]]).to(self.device)
        return r

    def _kernel_value(self, c, l, arg, pos, heads, value):
        """A computed kernel-iv value broadcast to the clean argument's [P, Hs, (dh)] at (pos, heads); fp32 on the device."""
        v = value if torch.is_tensor(value) else torch.as_tensor(np.load(value, allow_pickle=False) if isinstance(value, str)
                                                                 else np.asarray(value, dtype=np.float32))
        v = v.float()
        nh = len(heads) if heads is not None else self._karg_heads(l, arg)
        if v.dim() == (2 if arg == "beta" else 3) and tuple(v.shape[:2]) == (len(pos), nh):
            return v.contiguous().to(self.device)  # already [P, Hs, (dh)]: no reference forward (dh is checked at the write)
        ref = self._cached(c["name"], "k:" + arg, l)[pos]  # [P, H, (dh)]: the shape the override replaces
        ref = ref if heads is None else ref[:, heads]
        try:
            v = torch.broadcast_to(v, ref.shape)
        except RuntimeError:
            raise self._lab_error(f"kernel iv value of shape {list(v.shape)} does not broadcast to {list(ref.shape)} "
                                  f"([positions, heads, dh] of arg {arg!r} at layer {l})") from None
        return v.contiguous().to(self.device)

    @staticmethod
    def _kernel_ivs(layers, arg, pos, src, heads=None):
        """One kernel iv per layer in `layers` (heads: list or None = every head of the argument)."""
        return [{"kind": "kernel", "arg": arg, "layer": l, "pos": pos, "heads": heads, "src": src} for l in layers]

    # ------------------------------------------------------------------ ops
    def op_kernel_sweep(self, src: str, dst: str, arg: str = "q", pos="decision", layers="all", metric=None, top: int = 15,
                        heads: list | None = None, together: bool = False, per_head: bool = False, sets: dict | None = None):
        """Exact patching of a raw kernel argument of delta-rule / DPLR layers src -> dst at pos: head_sweep's shape for
        arg = q | k | v | beta | o (RWKV-7 has no beta; q is r). q / k / v / beta are the kernel's own arguments before its
        in-kernel l2-norm / sigmoid (a q patch at t changes only that position's read; k / v / beta change what is written
        at t and everything after); o replaces the head's kernel output (before the output norm and gate, whose scale is
        recomputed). Per layer (all heads together) by default; per_head=true sweeps every (layer, head) and saves the
        [layers, heads] array; heads=[[l, h], ...] sweeps those heads (together=true: jointly, one recovery); sets=
        {name: [layers]} patches each named layer set jointly. Returns recovery = (m_patched - m_dst) / (m_src - m_dst).
        beta is the kernel's own argument: fla DeltaNet / HF pass it post-sigmoid (zero = no write), fla Gated DeltaNet pre-sigmoid
        (zero = beta 0.5, or 1.0 with allow_neg_eigval: a strong write). Heads index the argument's own head axis (fla Gated DeltaNet with grouped value heads: q / k have num_heads)."""
        cd, cs = self._get_ctx(dst), self._get_ctx(src)
        m = self._metric(cd, metric)
        for l in range(self.L):
            if not self._has_kernel(l):
                raise self._lab_error(arch.refusal(self.arch, "kernel_sweep", "kernel", l))
        m_dst, m_src = self._eval_metric(cd, m, [[]])[0], self._eval_metric(cs, m, [[]])[0]
        den = m_src - m_dst
        Ls = list(range(self.L)) if layers == "all" else [int(x) for x in layers]

        def ev(ivsets):
            return (np.array(self._eval_metric(cd, m, [self._resolve_ivs(cd, ivs) for ivs in ivsets], batch=16)) - m_dst) / den
        out = {"m_dst": m_dst, "m_src": m_src, "arg": arg}
        if heads:
            ivs = [{"kind": "kernel", "arg": arg, "layer": int(l), "heads": [int(h)], "pos": pos, "src": src} for l, h in heads]
            if together:
                return {**out, "heads": heads, "recovery": float(ev([ivs])[0]), **self._reuse_report()}
            rec = ev([[iv] for iv in ivs])
            res = sorted(([int(l), int(h), self._rd(r)] for (l, h), r in zip(heads, rec)), key=lambda x: -abs(x[2]))
            return {**out, "per_head": res, **self._reuse_report()}
        if sets:
            rec = ev([self._kernel_ivs([int(l) for l in ls], arg, pos, src) for ls in sets.values()])
            return {**out, "sets": {k: self._rd(r) for k, r in zip(sets, rec)}, **self._reuse_report()}
        if per_head:
            pairs = [(l, h) for l in Ls for h in range(self._karg_heads(l, arg))]
            rec = ev([[{"kind": "kernel", "arg": arg, "layer": l, "heads": [h], "pos": pos, "src": src}] for l, h in pairs])
            nh = max(self._karg_heads(l, arg) for l in Ls)
            arr = np.full((len(Ls), nh), np.nan)
            for (l, h), r in zip(pairs, rec):
                arr[Ls.index(l), h] = r
            order = np.argsort(-np.abs(np.nan_to_num(arr)), axis=None)[:top]
            return {**out, "layers": Ls, "top": [[Ls[i // nh], int(i % nh), self._rd(arr.flat[i])] for i in order],
                    "sum_recovery": self._rd(np.nansum(arr)), "array": self._save(arr, f"kernel_{arg}_{src}_to_{dst}"),
                    **self._reuse_report()}
        rec = ev([[iv] for iv in self._kernel_ivs(Ls, arg, pos, src)])
        return {**out, "layers": Ls, "recovery": [self._rd(r) for r in rec],
                "array": self._save(rec, f"kernel_layers_{arg}_{src}_to_{dst}"), **self._reuse_report()}

    def _part_patch_recurrent(self, src, dst, heads, parts, pos, metric, together):
        """head_part_patch on delta / DPLR layers: parts query / output are kernel overrides (q = the read, o = the whole head
        output); pattern, key and value do not exist (they are written into the state at every earlier token)."""
        parts = list(parts or ["query", "output"])
        sets = [set(p.split("+")) for p in parts]
        bad = sorted({p for s in sets for p in s} - {"query", "output"})
        heads = [(int(l), int(h)) for l, h in heads]
        if not heads:
            raise self._lab_error("heads=[[layer, head], ...] required")
        l0 = heads[0][0]
        if bad:
            raise self._lab_error(f"head_part_patch is not available for {self.arch.family} layer {l0} ({self.arch.kind[l0]}) for parts {bad}: "
                                  f"there is no attention pattern; keys and values are written into the state at every earlier token. "
                                  f"Use head_sweep (whole-head patch) or parts ['query', 'output'] here (kernel_sweep arg=k / v patch the writes; "
                                  f"state ivs / state_attn show what the state holds)")
        cd, cs = self._get_ctx(dst), self._get_ctx(src)
        m = self._metric(cd, metric)
        if any(self.arch.kind[l] not in ("delta", "dplr") or not 0 <= h < self._karg_heads(l, "q") for l, h in heads):
            raise self._lab_error(f"head out of range (heads {self.H}) or not a delta / DPLR layer")
        m_dst, m_src = self._eval_metric(cd, m, [[]])[0], self._eval_metric(cs, m, [[]])[0]
        den = m_src - m_dst
        arg = {"query": "q", "output": "o"}
        units = [heads] if together else [[hh] for hh in heads]
        rows = []
        for unit in units:
            vals = {}
            for ps, s in zip(parts, sets):
                ivs = [{"kind": "kernel", "arg": arg[p], "layer": l, "heads": [h], "pos": pos, "src": src} for p in sorted(s) for l, h in unit]
                vals[ps] = self._eval_metric(cd, m, [self._resolve_ivs(cd, ivs)])[0] - m_dst
            row = {"head": list(unit[0]) if not together else None, "heads": [list(x) for x in unit] if together else None,
                   "recovery": {p: (v / den if abs(den) > 1e-6 else None) for p, v in vals.items()}, "delta": vals}
            rows.append({k: v for k, v in row.items() if v is not None})
        return {"m_dst": m_dst, "m_src": m_src, "pos": self._pos(cd, pos), "align": "position", "kernel": True,
                "per_head" if not together else "joint": rows if not together else rows[0]}

    # ------------------------------------------------------------------ fla transformer branch (kvmask.attend)
    def _kv_wrap(self, orig):
        """flash_attn_func of fla.layers.attn behind the dispatcher: per-row kernel ivs q / k / v (own head axis: k / v have
        the KV heads) before kvmask.attend, o after it, state ivs as key masks (keys J removed from every query >= P, in
        `heads`), captures k:q k:k k:v k:o k:p ([B, H, T, T]). Without spec and capture it is `orig` itself."""
        from .recurrent import kvmask

        sig = inspect.signature(orig)

        @functools.wraps(orig)
        def attend(*args, **kw):
            l = self._klayer
            spec, cap = self._kspec.get(l), self._kcap.get(l)
            if l is None or not (spec or cap):
                return orig(*args, **kw)
            b = sig.bind(*args, **kw)
            x = {n: b.arguments[n] for n in "qkv"}
            B, T = x["q"].shape[:2]
            for row, iv in spec or ():
                a = iv.get("arg")
                if iv["kind"] == "state" or a == "o":
                    continue
                if x[a] is b.arguments[a]:
                    x[a] = x[a].clone()
                _put(x[a], row, iv["pos_t"], iv["hidx"], iv["val"] if iv["val"] is not None else 0)
            b.arguments.update(x)
            ops = []
            for row, iv in spec or ():
                if iv["kind"] == "state":
                    kpos = torch.full((B, len(iv["J"])), -1, dtype=torch.long, device=x["q"].device)
                    kpos[row] = torch.tensor(iv["J"])
                    P = torch.full((B,), 1 << 30, dtype=torch.long, device=x["q"].device)
                    P[row] = iv["P"]
                    ops.append((kpos, P, iv["heads"]))
            kvmask.CUR["l"] = l
            kvmask.SPEC["mask"] = {l: ops} if ops else {}
            if "k:p" in (cap or ()):
                kvmask.SPEC["capture"] = {l: {"pos": torch.arange(T, device=x["q"].device)[None].expand(B, T), "what": ("p",)}}
            try:
                o = orig(*b.args, **b.kwargs)
                p = kvmask.CAP.pop(l, {}).get("p")
            finally:
                kvmask.SPEC["mask"], kvmask.SPEC["capture"] = {}, {}
            ov = [(row, iv) for row, iv in spec or () if iv.get("arg") == "o"]
            if ov:
                o = o.clone()
            for row, iv in ov:
                _put(o, row, iv["pos_t"], iv["hidx"], iv["val"] if iv["val"] is not None else 0)
            for site, t in (("k:q", x["q"]), ("k:k", x["k"]), ("k:v", x["v"]), ("k:o", o), ("k:p", p)):
                if site in (cap or ()) and t is not None:
                    self._kgot[site][l] = t.detach().float().cpu()
            return o
        return attend

    # ------------------------------------------------------------------ state removal (delta / DPLR layers)
    def _k_canon(self, b, names, kname):
        """fp32 (q, k, v, d, u, w) [B, H, T, *] (xarch.canon_x) of the kernel call b, with the live (overridden) arguments."""
        from .recurrent import gdn
        from .recurrent import xarch

        a = _raw(b)
        if names["beta"] is not None:
            return xarch.canon_x({"args": gdn.canon({**a, "q": a[names["q"]], "k": a[names["k"]], "v": a[names["v"]]})})
        return xarch.canon_x({"kw": {n: x for n, x in a.items() if torch.is_tensor(x)}, "kernel": kname, "scale": a.get("scale")})

    @staticmethod
    def _entries_E(c, row, J, P):
        """E_J(P) = sum_{j in J} k~_j(P-1) v_j^T, [1, H, dk, dv] fp32: the zero-start replay over [min J, P) with v masked to
        J and the transitions kept (exact: the transitions A_t do not depend on S). c = xarch.canon_x tuple; J sorted."""
        from .recurrent import xarch

        q, k, v, d, u, w = (x[row: row + 1] for x in c)
        j0 = J[0]
        vm = torch.zeros_like(v[:, :, j0:P])
        vm[:, :, [j - j0 for j in J]] = v[:, :, J]
        return xarch.recur_x(q[:, :, j0:P], k[:, :, j0:P], vm, d[:, :, j0:P], u[:, :, j0:P], w[:, :, j0:P])[1]

    def _state_writes(self, c, sw):
        """[(row, P, fn)] for the state ivs sw = [(row, iv)] of one kernel call: S after P tokens becomes S - E (or, mode
        'rand', S - E + R with R a random matrix of E's Frobenius norm per head), in the ivs' heads."""
        out, T = [], c[0].shape[2]
        for row, iv in sw:
            J, P = sorted(iv["J"]), iv["P"]
            if J[0] < 0 or J[-1] >= T or P > T:
                raise self._lab_error(f"state iv entries {J[0]}..{J[-1]} / at {P} outside the kernel call of {T} tokens")
            E = self._entries_E(c, row, J, P)
            R = 0
            if iv["mode"] == "rand":
                R = torch.randn(E.shape[1:], generator=torch.Generator().manual_seed(iv["seed"])).to(E)[None]
                R = R * (E.flatten(2).norm(dim=-1) / R.flatten(2).norm(dim=-1).clamp_min(1e-30))[..., None, None]
            hm = torch.ones(1, E.shape[1], 1, 1, device=E.device)
            if iv["hidx"] is not None:
                hm = torch.zeros_like(hm)
                hm[:, iv["hidx"].to(E.device)] = 1
            out.append((row, P, lambda S, E=E, R=R, hm=hm: S - hm * (E - R)))
        return out

    @staticmethod
    def _shift_iv(iv, p0):
        """An iv for a suffix forward starting at p0 (the clean prefix [0, p0) cached): positions shift by -p0."""
        r = {**iv, "pos_t": iv["pos_t"] - p0}
        if "J" in iv:
            r["J"], r["P"] = [j - p0 for j in iv["J"]], iv["P"] - p0
        return r

    def _entry_pos(self, c, spec):
        """Token positions of an entry set: span name, list (ints and span names), {"range": [s, e]}; None = empty."""
        if spec is None:
            return []
        if isinstance(spec, dict) and "range" in spec:
            s, e = spec["range"]
            return list(range(max(int(s), 0), min(int(e), len(c["ids"]))))
        return self._pos(c, spec) if spec != [] else []

    def _resolve_state_iv(self, c, iv):
        """{'kind': 'state', 'layer', 'entries': span | list | {'range': [s, e]}, 'at': 'end' | position, 'heads': [..] | None,
        'mode': 'remove' | 'rand', 'seed': 0}: the entries written at the tokens J are removed from layer l's state after P tokens
        (at='end': P = max J + 1, W1's post-pair removal; at=P > max J: the propagated removal, the entries carried through the
        later transitions and subtracted before the read at P; a negative int counts from the end of the context as every
        int position does: at=-3 is P = T-3, i.e. removed before the read at t-2; a span / 'decision' is its first position). Per head; heads index the state's heads. mode='rand' replaces E
        by a random matrix of the same Frobenius norm per head (W1 `nq`). An empty entry set or heads=[] is a no-op (None: the
        iv is dropped, nothing is split). fla transformer: the keys J are masked out of every query >= P in `heads` (softmax
        analogue; mode 'remove' only)."""
        l = int(iv["layer"])
        if not 0 <= l < self.L:
            raise self._lab_error(f"state iv layer {l} out of range (0..{self.L - 1})")
        if self.arch.kind[l] not in ("delta", "dplr") and not self._kvsoft(l):
            raise self._lab_error(arch.refusal(self.arch, "state iv", "kernel", l, "kernel ivs or patch_sweep"))
        mode = iv.get("mode", "remove")
        if mode not in ("remove", "rand"):
            raise self._lab_error(f"state iv mode must be 'remove' or 'rand', got {mode!r}")
        if mode == "rand" and self._kvsoft(l):
            raise self._lab_error("state iv mode 'rand' needs a state matrix; the fla transformer has key masks only (mode 'remove')")
        J = self._entry_pos(c, iv.get("entries"))
        heads = iv.get("heads")
        if not J or (heads is not None and len(heads) == 0):
            return None
        if heads is not None and not all(0 <= int(h) < self._nh(l) for h in heads):
            raise self._lab_error(f"head out of range for a state iv at layer {l} ({self._nh(l)} heads)")
        at = iv.get("at", "end")
        if at in (None, "end"):
            P = J[-1] + 1
        elif isinstance(at, int):  # negative = from the end, as every int position (_pos): at=-3 is position T-3 (t-2)
            P = int(at) + len(c["ids"]) if int(at) < 0 else int(at)
            if P < 0:
                raise self._lab_error(f"state iv at={at} is before the start of the context ({len(c['ids'])} tokens)")
        else:
            P = min(self._pos(c, at))
        if P <= J[-1] and not self._kvsoft(l):  # (a key mask may start before the keys: P = 0 hides them from every query)
            raise self._lab_error(f"state iv at={P} must be after the last entry ({J[-1]}): the write at P removes what tokens < P wrote")
        hs = None if heads is None else [int(h) for h in heads]
        return {"kind": "state", "site": "state", "layer": l, "J": J, "P": P, "heads": hs, "mode": mode, "seed": int(iv.get("seed", 0)),
                "hidx": None if hs is None else torch.tensor(hs, device=self.device), "pos_t": torch.tensor([P]), "dep": J[0], "head": None}

    # ------------------------------------------------------------------ conv taps
    def _conv_parts(self, l, arg):
        """(pre-conv projection fn x -> [B, T, C], W [C, K], bias, activation, head size, repeat) of kernel argument q | k | v."""
        m = self.arch.mixer[l]
        if hasattr(m, "conv1d"):  # HF Qwen3-Next / Qwen3.5: one joint conv over [q | k | v] channels
            kd, vd = m.key_dim, m.value_dim
            lo, hi = {"q": (0, kd), "k": (kd, 2 * kd), "v": (2 * kd, 2 * kd + vd)}[arg]

            def proj(x):
                if not hasattr(m, "in_proj_qkvz"):  # HF Qwen3.5: in_proj_qkv's channels are already [q | k | v]
                    return m.in_proj_qkv(x)[..., lo:hi]
                q, k, v, _, _, _ = m.fix_query_key_value_ordering(m.in_proj_qkvz(x), m.in_proj_ba(x))
                return torch.cat([t.reshape(*t.shape[:2], -1) for t in (q, k, v)], -1)[..., lo:hi]
            bias = None if m.conv1d.bias is None else m.conv1d.bias[lo:hi]
            return proj, m.conv1d.weight[lo:hi, 0, :], bias, m.activation, \
                (m.head_v_dim if arg == "v" else m.head_k_dim), (1 if arg == "v" else m.num_v_heads // m.num_k_heads)
        conv = getattr(m, f"{arg}_conv1d", None)
        if conv is None:
            raise self._lab_error(f"conv_tap needs a short convolution on {arg}; this {self.arch.family} layer {l} has none")
        return getattr(m, f"{arg}_proj"), conv.weight[:, 0, :], conv.bias, getattr(conv, "activation", None), \
            (m.head_v_dim if arg == "v" else m.head_k_dim), 1

    def _conv_arg(self, l, arg, tap, x, pos):
        """Kernel argument `arg` of layer l at positions pos [B, P] recomputed from the layer input x [B, T, d] with conv tap
        `tap` (-3..0; K-1+tap is the index in the weights; None = none) zeroed -> fp32 [B, P, H, dh] (the argument before the
        kernel's l2-norm, as keys_with_tap_zeroed). RWKV-7: k only, tap -1 = the previous-token part of the token shift."""
        if self.arch.kind[l] == "dplr":
            from .recurrent import rwkv7_readout

            return rwkv7_readout.key_shift_ablated(self.arch.mixer[l], x, pos, drop_prev=tap is not None).float()
        proj, W, bias, act, dh, rep = self._conv_parts(l, arg)
        P, W = proj(x).float(), W.float()
        K, B = W.shape[1], x.shape[0]
        ar = torch.arange(B, device=x.device)[:, None]
        y = 0
        for i in range(K):
            if tap is not None and i == K - 1 + tap:
                continue
            pp = pos - (K - 1) + i
            y = y + P[ar, pp.clamp(min=0)] * (pp >= 0)[..., None] * W[:, i]
        if bias is not None:
            y = y + bias.float()
        if act in ("silu", "swish"):
            y = torch.nn.functional.silu(y)
        elif act is not None:
            raise self._lab_error(f"conv activation {act!r} not supported")
        y = y.view(B, pos.shape[1], -1, dh)
        return y.repeat_interleave(rep, 2) if rep > 1 else y

    def _conv_live(self, l, iv, row):
        """Value of a live conv_tap iv for batch row `row` of the running kernel call: [P, Hs, dh]."""
        pos = iv["pos_t"].to(self.device)[None]
        v = self._conv_arg(l, iv["arg"], iv["tap"], self._kx[l][row: row + 1], pos)[0]
        return v if iv["hidx"] is None else v[:, iv["hidx"]]

    def _resolve_conv_tap(self, c, iv):
        """{'kind': 'conv_tap', 'layer', 'arg': 'q'|'k'|'v', 'tap': -3..0 | None, 'pos', 'heads', 'input': 'live'|'clean'}: the
        argument at pos is recomputed from the layer input with one short-conv tap zeroed (tap -3 = the oldest of the four, 0 =
        the current token; None zeroes nothing and reproduces the captured argument) and substituted as a kernel override.
        input='clean' takes the context's clean layer input (X4 / W2b: joint layer sets, each layer's own clean tap
        ablation), 'live' the layer input of the running forward. RWKV-7: arg 'k' and tap -1 only."""
        l, arg, tap = int(iv["layer"]), iv.get("arg", "k"), iv.get("tap")
        if not 0 <= l < self.L:
            raise self._lab_error(f"conv_tap layer {l} out of range (0..{self.L - 1})")
        if self.arch.kind[l] not in ("delta", "dplr"):
            raise self._lab_error(arch.refusal(self.arch, "conv_tap", "kernel", l, "kernel ivs"))
        dplr = self.arch.kind[l] == "dplr"
        if arg not in (("k",) if dplr else ("q", "k", "v")) or (dplr and tap not in (None, -1)):
            raise self._lab_error("conv_tap on RWKV-7: arg 'k' with tap -1 (the token shift's previous-token part) only" if dplr
                                  else f"conv_tap arg must be q, k or v, got {arg!r}")
        K = 2 if dplr else self._conv_parts(l, arg)[1].shape[1]
        if tap is not None and not (-1 if dplr else -(K - 1)) <= int(tap) <= (-1 if dplr else 0):
            raise self._lab_error(f"conv_tap tap must be null or in {-(K - 1)}..0 (kernel size {K}), got {tap!r}")
        mode = iv.get("input", "live")
        if mode not in ("live", "clean"):
            raise self._lab_error(f"conv_tap input must be 'live' or 'clean', got {mode!r}")
        pos = self._pos(c, iv.get("pos", "decision"))
        heads = iv.get("heads")
        nh = self._karg_heads(l, arg)
        if heads is not None and not all(0 <= int(h) < nh for h in heads):
            raise self._lab_error(f"head out of range for conv_tap {arg!r} at layer {l} ({nh} heads)")
        hs = None if heads is None else [int(h) for h in heads]
        r = {"kind": "conv_tap" if mode == "live" else "kernel", "site": "kernel", "layer": l, "arg": arg, "tap": None if tap is None else int(tap),
             "pos_t": torch.tensor(pos), "head": None, "heads": hs, "hidx": None if hs is None else torch.tensor(hs, device=self.device),
             "val": None, "dep": min(pos) - (K - 1)}
        if mode == "clean":
            x = self._cached(c["name"], "k:x", l)[None].to(self.device, self.hf.dtype)
            v = self._conv_arg(l, arg, r["tap"], x, torch.tensor(pos, device=self.device)[None])[0]
            r["val"], r["dep"] = (v if hs is None else v[:, hs]).to(self.device), min(pos)
        return r

    # ------------------------------------------------------------------ state_attn
    def _state_capture(self, ids, Ls, extra=None, ivs=None):
        """One forward over ids (under the resolved ivs, if any) capturing the kernel sites of layers Ls:
        ({l: {name: [1, T, ...] cpu fp32}}, got of the other sites)."""
        kind = self.arch.kind[Ls[0]]
        sites = {f"k:{n}": list(Ls) for n in KSITES[kind]}
        _, got = self._forward([list(ids)], [ivs or []], capture={**sites, **(extra or {})}, lp_pos=[[]])
        return {l: {n: got[f"k:{n}"][l] for n in KSITES[kind] if l in got[f"k:{n}"]} for l in Ls}, got

    def _canon_layer(self, l, cap):
        """xarch.canon_x tuple (q, k, v, d, u, w) of layer l from its captured sites."""
        from .recurrent import xarch

        if self.arch.kind[l] == "ssd":
            return ssd_canon(cap, self.H)
        if self.arch.kind[l] == "delta":
            if "g" not in cap:
                raise self._lab_error(f"layer {l}: the decay could not be captured (non-canonical kernel call)")
            return xarch.canon_x({"args": (cap["q"], cap["k"], cap["v"], cap["g"], self._beta_canon(l, cap["beta"]))})
        kw = {"r": cap["q"], "k": cap["k"], "v": cap["v"], "w": cap["w"], "a": cap["a"], **({"kk": cap["kk"]} if "kk" in cap else {"b": cap["b"]})}
        return xarch.canon_x({"kw": kw, "kernel": "rwkv7", "scale": 1.0})

    def _beta_canon(self, l, beta):
        """The kernel's raw beta -> post-sigmoid (fla Gated DeltaNet applies the sigmoid inside the kernel)."""
        m = self.arch.mixer[l]
        if type(m).__name__ == "GatedDeltaNet" and self.arch.family == "fla_delta":
            return beta.float().sigmoid() * (2 if getattr(m, "allow_neg_eigval", False) else 1)
        return beta

    def _beta_row(self, l, cap):
        """Write strength beta [H, T] (post-sigmoid) of a delta layer, Δ of a Mamba2 layer, None for RWKV-7."""
        if self.arch.kind[l] == "ssd":
            return cap["dt"][0].float().transpose(0, 1)
        return None if self.arch.kind[l] != "delta" else self._beta_canon(l, cap["beta"])[0].float().transpose(0, 1)

    def _head_map(self, l, cap, o_t, t):
        """The frozen-norm linear map from a head's kernel output at position t to its o_proj-input slice:
        z_h = (c - centre * mean(c)) * S for a contribution c [H, dv]; S [H, dv] = output-norm scale at the actual o_t times
        weight and gate; plus the terms that are not a function of c: `bias` (RWKV-7 GroupNorm bias times gate) and `bonus`
        (RWKV-7: the token's own (r . k . r_k) v times gate, booked to the query token). Returns (S, centre, bias, bonus), cpu."""
        m, dev = self.arch.mixer[l], self.device
        x = cap["x"].to(dev, self.hf.dtype)
        H, dv = o_t.shape
        if self.arch.kind[l] == "ssd":  # Mamba2: gated RMSNorm over all heads' channels at once, (o * silu(z)) / rms * weight
            gate = m.in_proj(x)[0, t, : m.intermediate_size].float().view(H, dv)
            g = torch.nn.functional.silu(gate)
            inv = torch.rsqrt(((o_t * g) ** 2).mean() + m.norm.variance_epsilon)
            S = (m.norm.weight.float().view(H, dv) * g * inv).cpu()
            skip = (m.D.float()[:, None] * cap["v"][0, t].to(dev).float().view(H, dv)).cpu()  # D x_t: booked to the query token
            return S, False, torch.zeros(H, dv), skip * S
        if self.arch.kind[l] == "dplr":
            from .recurrent import rwkv7_readout

            g = rwkv7_readout.gate(m, x)[0, t].float().reshape(H, dv)
            gn = m.g_norm
            inv = torch.rsqrt(o_t.var(-1, unbiased=False) + gn.eps)[:, None]
            r, k, v = (cap[n][0, t].to(dev) for n in ("q", "k", "v"))
            bonus = (rwkv7_readout.bonus(r, k, v, m.r_k) * g).cpu()
            return (gn.weight.float().view(H, dv) * inv * g).cpu(), True, (gn.bias.float().view(H, dv) * g).cpu(), bonus
        from .recurrent import gdn

        z = gdn.gate_z(m, x)
        zt = None if z is None else z[0, t]  # [H, dv]
        fla = hasattr(m, "o_proj")
        nm = m.o_norm if fla else m.norm
        eps = getattr(nm, "variance_epsilon", getattr(nm, "eps", None))
        eps = torch.finfo(torch.float32).eps if eps is None else eps
        one = torch.ones(1, H, dv, device=dev, dtype=(m.o_proj if fla else m.out_proj).weight.dtype)
        w1 = (nm(one) if zt is None else nm(one, zt[None]))[0] if fla else nm(one[0], zt)  # = weight * gate / sqrt(1 + eps)
        S = w1.float().cpu() * (1 + eps) ** 0.5 * torch.rsqrt((o_t ** 2).mean(-1) + eps)[:, None].cpu()
        return S, False, torch.zeros(H, dv), torch.zeros(H, dv)

    def _dla_target(self, c, metric, dir, notes):
        """(ids, readout label, u_at(p, final residual) -> (u, const)) for the DLA of state_attn: the metric's first-token logit
        difference through the frozen final norm, a probe direction, or dir=<name> (unit projection), as head_sources."""
        if dir is not None:
            u = self._dir(dir).float().cpu()
            u = u / u.norm()
            return list(c["ids"]), f"dir:{dir if isinstance(dir, str) else 'vector'}", lambda p, x: (u, 0.0)
        m = self._metric(c, metric)
        if "stat" in m:
            raise self._lab_error("state_attn's dla needs a readout or probe metric (or dir=), not a head statistic")
        if "probe" in m:
            u = self._dir(m["probe"]).float().cpu()
            return list(c["ids"]), f"probe:{m['probe']}@L{int(m['layer'])}", lambda p, x: (u / u.norm(), 0.0)
        base = list(c["ids"]) + self._enc(m.get("suffix", ""))
        ta, tb = self._enc(m["a"]), self._enc(m["b"])
        if len(ta) > 1 or len(tb) > 1:
            notes.append("multi-token a/b: dla uses the first token of each")
        du = (self.W_U[ta[0]] - self.W_U[tb[0]]).float().cpu()
        return base, f"logit({m['a']!r}) - logit({m['b']!r})", lambda p, x: self._final_u(du, x[p])

    @staticmethod
    def _span_label(c, s, n_ctx):
        """Smallest named span containing token s ('suffix' past the context, 'other' if none)."""
        if s >= n_ctx:
            return "suffix"
        ins = sorted((e - b, n) for n, (b, e) in c["spans"].items() if b <= s < e)
        return ins[0][1] if ins else "other"

    def op_write_strength(self, ctx: str, skip: int = 2, bins: int = 20):
        """Distribution of the write strength over one context's tokens (pub1 P5): per (layer, head) a histogram over [0, 1] of beta_t
        (delta layers, post-sigmoid; Mamba2 is refused), and for RWKV-7 (dplr) the erase strength ||b_t|| / ||a_t|| (b = kk * iclr, a = -kk), over
        the tokens >= skip. One forward. -> {layers, hist [L][H][bins], median [L][H], n}."""
        c = self._get_ctx(ctx)
        Ls = [l for l in range(self.L) if self.arch.kind[l] in ("delta", "dplr")]
        if not Ls:  # softmax / Mamba2 models: no delta / DPLR write strength
            raise self._lab_error(arch.refusal(self.arch, "write_strength", "kernel", 0, "state_attn (Mamba2: beta = Delta)"))
        caps, _ = self._state_capture(c["ids"], Ls)
        hist, med = [], []
        for l in Ls:
            cap = caps[l]
            if self.arch.kind[l] == "delta":
                s = self._beta_row(l, cap)  # [H, T]
            else:
                # dplr args (b, a) or the fused kernel's (kk, a): b = kk * a, a_dplr = -kk (xarch.canon_x)
                b, a = (cap["b"], cap["a"]) if "b" in cap else (cap["kk"] * cap["a"], cap["kk"])
                s = (b[0].float().norm(dim=-1) / a[0].float().norm(dim=-1).clamp_min(1e-9)).transpose(0, 1)
            s = s[:, int(skip):].clamp(0, 1)
            hist.append([torch.histc(s[h], bins=int(bins), min=0.0, max=1.0).tolist() for h in range(s.shape[0])])
            med.append(s.median(dim=-1).values.tolist())
        return {"layers": Ls, "hist": hist, "median": med, "n": int(len(c["ids"]) - int(skip))}

    def op_state_attn(self, ctx: str, layer: int, head=0, query="decision", spans: list | None = None, metric: dict | None = None,
                      dir: str | None = None, by: str = "token", top: int = 15, entries: list | None = None, queried: int | None = None,
                      ivs: list | None = None):
        """Exact implicit attention of a delta-rule / DPLR head (the recurrent analogue of head_sources). The layer output at
        query t is o_t = sum_j a_{t,j} v_j with a_{t,j} = <k~_j(t), q_t> (xarch._ia; k~_j(t) = A_t ... A_j+1 k_j is the write key
        carried through the later transitions): exact, not an approximation. Per source token j: a (signed; averaged over several
        queries), beta_j (write strength; delta rule only), retention = ||k~_j(t)|| / ||k_j|| (how much of the write is left),
        cos = cos(k~_j(t), q_t), av_norm = |a| ||v_j||, and dla = the frozen-norm direct logit attribution of a_{t,j} v_j: through
        the head's output norm (scale frozen at the actual o_t) / gate / o_proj and the final norm frozen at the query's final
        residual (metric: first-token logit difference of a vs b, as dla / head_sources; probe metrics and dir=<name> as
        head_sources). RWKV-7: the GroupNorm is centred, its bias is booked to totals.bias_dla, the bonus term (r . k . r_k) v_t
        to the query token's row (totals.bonus_dla), and the LayerNorm final norm's bias is `const` (not per head). totals:
        recon_rel_err = ||sum_j a v - o_t|| / ||o_t|| (kernel output; worst over queries), dla_sum = sum of the per-source dla
        (+ bias_dla) against dla_actual (the head's dla from its captured o_proj input; equal to ~1e-6 in fp32). head=<int>
        returns the span table (spans partition the tokens: each token goes to the smallest span containing it, 'suffix' for
        readout suffix tokens, 'other' otherwise), the top sources by |dla| and the most attended; by='span' only the span
        table. head='all' returns recon_rel_err / dla_sum / dla_actual per head and saves arrays [H, spans] (`array`: dla,
        `array_a`: signed attention sum); spans=[names] restricts the span columns. Several queries are averaged (a, dla; each
        with its own final norm). entries=[spec, ...] (one entry group per spec, e.g. the eight city tokens) with queried=<index>
        adds the key-geometry statistics of head_stats per head (share, argmax, a_q, cos_q, contrast; with one position per
        group also ret_q, or_share, rho; averaged over the queries): head='all' as columns of per_head, one head in `stats`;
        and saves the effective keys k~_j(t) of the groups' positions at the last query (`array_keys` [H, P, dk], positions in
        `entry_pos`) with that query's canonical q_t (`array_q` [H, dk]; a_{t,j} = <k~_j(t), q_t>): the capture the
        addressability-law bound (max-share query over K~) is computed from. With one position per group the columns also include
        the realised query's geometry in the span of the eight keys (head_stats: gamma_obs, load_mean, S_obs, tilt). ivs=[...]
        computes everything on the forward under those interventions (any iv kind; the map of a head under an upstream patch /
        removal; the DLA's frozen norms are the intervened run's). HF Mamba2 (kind 'ssd'): q = C_t, k~_j = Δ_j B_j carried
        through e^{ΔA} (diagonal), v = x; the D x_t skip is booked to the query token (totals.bonus_dla) and enters
        recon_rel_err; `beta` is Δ; with ngroups = 1 every head reads with the same C_t (`selectors`: count selectors, not heads).
        Cost: one forward plus a replay (~1 s on a 1.3B model)."""
        c = self._get_ctx(ctx)
        layer, top = int(layer), int(top)
        if not 0 <= layer < self.L:
            raise self._lab_error(f"layer in [0,{self.L})")
        if self.arch.kind[layer] not in RECURRENT:
            raise self._lab_error(arch.refusal(self.arch, "state_attn", "kernel", layer, "attn / head_sources (softmax) or head_sweep"))
        if by not in ("token", "span"):
            raise self._lab_error("by must be 'token' or 'span'")
        allh = head == "all"
        if not allh and not 0 <= int(head) < self._nh(layer):
            raise self._lab_error(f"head in [0,{self._nh(layer)}) or 'all'")
        notes = []
        base, readout, u_at = self._dla_target(c, metric, dir, notes)
        T, n_ctx = len(base), len(c["ids"])
        qpos = [T - 1] if query in (None, "decision") else self._pos(c, query)
        caps, got = self._state_capture(base, [layer], extra={"head": [layer], "resid": [self.L - 1]}, ivs=self._resolve_ivs(c, ivs))
        cap = caps[layer]
        cn = self._canon_layer(layer, cap)
        q_, k_, v_, d_, u_, w_ = (x[0] for x in cn)  # [H, T, *]
        H = self._nh(layer)
        Wo = self._oproj(layer).weight.float().cpu().view(self.d, H, self._hd(layer))
        z_act, o_k = got["head"][layer][0], cap["o"][0]  # [T, H, hd], [T, H, dv]
        probe_layer = int(self._metric(c, metric)["layer"]) if dir is None and "probe" in self._metric(c, metric) else None
        nq = len(qpos)
        acc = {n: torch.zeros(H, T) for n in ("a", "ret", "cos", "av", "dla")}
        recon, dla_act, bias_dla, bonus_dla, const = torch.zeros(H), torch.zeros(H), torch.zeros(H), torch.zeros(H), 0.0
        Kt, norms = torch.zeros(H, 0, k_.shape[-1]), {}  # Kt[h, j] = k~_j(i) after step i
        for i in range(max(qpos) + 1):
            if i > 0:
                Kt = d_[:, i, None] * Kt + u_[:, i, None] * (Kt * w_[:, i, None]).sum(-1, keepdim=True)
            Kt = torch.cat([Kt, k_[:, i: i + 1]], 1)
            if i in qpos:
                norms[i] = Kt.norm(dim=-1)
        ssd = self.arch.kind[layer] == "ssd"
        for t in qpos:
            a = arch_ia(cn, t)[0]  # [H, t+1]
            av = a[..., None] * v_[:, : t + 1]  # [H, t+1, dv]
            sk = self.arch.mixer[layer].D.float().cpu()[:, None] * v_[:, t] if ssd else 0  # Mamba2's D x_t skip is part of the kernel output
            recon = torch.maximum(recon, (av.sum(1) + sk - o_k[t]).norm(dim=-1) / (o_k[t].norm(dim=-1) + 1e-12))
            S, centre, bias, bonus = self._head_map(layer, cap, o_k[t].to(self.device).float(), t)
            zc = (av - av.mean(-1, keepdim=True) if centre else av) * S[:, None]
            u, const = u_at(t, got["resid"][self.L - 1][0])
            if probe_layer is not None and layer > probe_layer:
                u = u * 0
            uh = torch.einsum("dhk,d->hk", Wo, u)  # [H, hd]: each head's slice of o_proj^T u
            dj = (zc * uh[:, None]).sum(-1)  # [H, t+1]
            bd, bn = (bias * uh).sum(-1), (bonus * uh).sum(-1)
            dj[:, t] = dj[:, t] + bn
            bias_dla, bonus_dla = bias_dla + bd / nq, bonus_dla + bn / nq
            dla_act = dla_act + (z_act[t] * uh).sum(-1) / nq
            sl = slice(0, t + 1)
            acc["a"][:, sl] += a / nq
            acc["dla"][:, sl] += dj / nq
            acc["av"][:, sl] += av.norm(dim=-1) / nq
            acc["ret"][:, sl] += norms[t] / (k_[:, : t + 1].norm(dim=-1) + 1e-12) / nq
            acc["cos"][:, sl] += a / (norms[t] * q_[:, t].norm(dim=-1)[:, None] + 1e-12) / nq
        hst, keys_out = {}, {}
        if entries is not None:
            groups, qi = self._entry_groups(c, entries, queried, qpos)
            for t in qpos:
                st, Kt, epos = head_stats(cn, t, groups, qi)
                for n, x in st.items():
                    hst[n] = hst.get(n, 0) + x / nq
            keys_out = {"entry_pos": epos, "array_keys": self._save(Kt.numpy(), f"state_attn_keys_{ctx}_L{layer}"),
                        "array_q": self._save(q_[:, max(qpos)].numpy(), f"state_attn_q_{ctx}_L{layer}")}
        beta = self._beta_row(layer, cap)  # [H, T] or None
        dla_h = acc["dla"].sum(-1) + bias_dla
        ns = max(qpos) + 1
        labels = [self._span_label(c, s, n_ctx) for s in range(T)]
        names = list(spans) if spans else sorted(set(labels[:ns]))
        col = {n: i for i, n in enumerate(names)}
        sp_dla, sp_a, sp_abs = (torch.zeros(H, len(names)) for _ in range(3))
        for s in range(ns):
            if labels[s] in col:
                sp_dla[:, col[labels[s]]] += acc["dla"][:, s]
                sp_a[:, col[labels[s]]] += acc["a"][:, s]
                sp_abs[:, col[labels[s]]] += acc["a"][:, s].abs()
        common = {"ctx": ctx, "layer": layer, "kind": "implicit", "readout": readout, "query": [[p, self.tok.decode([base[p]])] for p in qpos[:8]],
                  **({"notes": notes} if notes else {}), **({"ivs": len(ivs)} if ivs else {}), **self._selectors(layer)}
        if allh:
            ph = [{"head": h, "recon_rel_err": float(recon[h]), "dla_sum": float(dla_h[h]), "dla_actual": float(dla_act[h]),
                   "a_sum": float(acc["a"][h].sum()), **{n: float(x[h]) for n, x in hst.items()}} for h in range(H)]
            order = torch.argsort(-dla_h.abs())[:top]
            return {**common, "head": "all", "spans": names, "per_head": ph, "top_heads": [[int(h), round(float(dla_h[h]), 4)] for h in order],
                    "totals": {"recon_rel_err": float(recon.max()), "dla_err_max": float((dla_h - dla_act).abs().max()), "const": const},
                    "array": self._save(sp_dla.numpy(), f"state_attn_dla_{ctx}_L{layer}"), "array_a": self._save(sp_a.numpy(), f"state_attn_a_{ctx}_L{layer}"),
                    **keys_out}
        h = int(head)
        tot = float(dla_h[h])
        frac = lambda x: float(x / tot) if abs(tot) > 1e-9 else None  # noqa: E731
        totals = {"a_sum": float(acc["a"][h].sum()), "a_abs_sum": float(acc["a"][h].abs().sum()), "recon_rel_err": float(recon[h]),
                  "dla_sum": tot, "dla_actual": float(dla_act[h]), "bias_dla": float(bias_dla[h]), "bonus_dla": float(bonus_dla[h]), "const": const}
        span_rows = sorted(({"span": n, "weight": float(sp_a[h, i]), "abs_share": float(sp_abs[h, i] / (acc["a"][h].abs().sum() + 1e-12)),
                             "dla": float(sp_dla[h, i]), "dla_frac": frac(sp_dla[h, i])} for n, i in col.items()), key=lambda r: -abs(r["dla"]))
        out = {**common, "head": h, "totals": totals, "spans": span_rows,
               **({"stats": {n: float(x[h]) for n, x in hst.items()}, **keys_out} if hst else {})}
        if by == "token":
            def row(s):
                return {"pos": s, "token": self.tok.decode([base[s]]), "span": labels[s], "a": float(acc["a"][h, s]),
                        "beta": None if beta is None else float(beta[h, s]), "retention": float(acc["ret"][h, s]), "cos": float(acc["cos"][h, s]),
                        "av_norm": float(acc["av"][h, s]), "dla": float(acc["dla"][h, s]), "dla_frac": frac(acc["dla"][h, s])}
            valid = torch.arange(T) < ns
            by_dla = torch.where(valid, acc["dla"][h].abs(), torch.tensor(-1.0)).topk(min(top, ns)).indices
            by_a = torch.where(valid, acc["a"][h].abs(), torch.tensor(-1.0)).topk(min(5, ns)).indices
            out["tokens"] = [row(int(s)) for s in by_dla]
            out["top_attended"] = [row(int(s)) for s in by_a]
        return out

    def _attn_implicit(self, c, Ls, query, spans, top):
        """attn on delta / DPLR layers: per head and span the |a| share (sum of |a_{t,j}| over the span's tokens over the sum over
        all sources, averaged over the queries) and the signed sum of a, from the exact implicit attention."""
        missing = [s for s in (spans or []) if s not in c["spans"]]
        spans = [s for s in (spans or sorted(c["spans"])) if s in c["spans"]]
        q, T = self._pos(c, query), len(c["ids"])
        caps, _ = self._state_capture(c["ids"], Ls)
        A, Sg = np.zeros((len(Ls), self.H, len(spans))), np.zeros((len(Ls), self.H, len(spans)))
        sp = [self._pos(c, s) for s in spans]
        for i, l in enumerate(Ls):
            cn = self._canon_layer(l, caps[l])
            ab, sg = torch.zeros(self._nh(l), T), torch.zeros(self._nh(l), T)
            for t in q:
                a = arch_ia(cn, t)[0]
                ab[:, : t + 1] += a.abs() / len(q)
                sg[:, : t + 1] += a / len(q)
            ab = ab / (ab.sum(-1, keepdim=True) + 1e-12)
            for j, ps in enumerate(sp):
                A[i, :len(ab), j], Sg[i, :len(ab), j] = ab[:, ps].sum(-1).numpy(), sg[:, ps].sum(-1).numpy()
        out = {}
        for j, s in enumerate(spans):
            o = np.argsort(-A[:, :, j], axis=None)[:top]
            out[s] = [[Ls[k // self.H], int(k % self.H), round(float(A[:, :, j].flat[k]), 3)] for k in o]
        return {"kind": "implicit", "spans": spans, "skipped_missing": missing, "top_heads": out, "array": self._save(A, f"attn_{c['name']}"),
                "array_signed": self._save(Sg, f"attn_signed_{c['name']}"),
                "note": "implicit attention a_{t,j} (exact): |a| share per span in `array`, signed sum in `array_signed`"}

    # ------------------------------------------------------------------ head-statistic metric
    def _entry_groups(self, c, entries, queried, tq):
        """Entry groups (each a position spec -> positions) and the queried index, checked against the read positions tq."""
        if not isinstance(entries, list) or len(entries) < 2:
            raise self._lab_error("entries must be a list of >= 2 entry specs (position / span / list / {'range': [s, e]}), one per group")
        groups = [self._entry_pos(c, g) for g in entries]
        if any(not g for g in groups):
            raise self._lab_error("every entry group needs at least one position")
        if not isinstance(queried, int) or not 0 <= queried < len(groups):
            raise self._lab_error(f"queried must be an int index into entries (0..{len(groups) - 1}), got {queried!r}")
        if max(max(g) for g in groups) > min(tq):
            raise self._lab_error(f"entries must be at or before the read position {min(tq)}")
        return groups, queried

    def _stat_plan(self, c, m):
        """A head-statistic metric {'stat', 'layer', 'head', 'entries': [spec, ...], 'queried': i, 'pos': 'decision'} resolved
        on context c: (layer, head, groups, queried, read positions)."""
        stat, l, h = m["stat"], int(m.get("layer", -1)), m.get("head")
        if stat not in HEAD_STATS:
            raise self._lab_error(f"stat must be one of {list(HEAD_STATS)}, got {stat!r}")
        if not 0 <= l < self.L:
            raise self._lab_error(f"head-statistic metric: layer {l} out of range (0..{self.L - 1})")
        soft = self._kvsoft(l)
        if not soft and self.arch.kind[l] not in RECURRENT:
            raise self._lab_error(arch.refusal(self.arch, "head-statistic metric", "kernel", l, "a readout or probe metric"))
        if soft and stat not in ("share", "argmax", "a_q"):
            raise self._lab_error(f"stat {stat!r} needs effective keys (delta / DPLR layers); the fla transformer has share / argmax / a_q (from p)")
        if not isinstance(h, int) or not 0 <= h < self._nh(l):
            raise self._lab_error(f"head-statistic metric needs head=<int> in [0,{self._nh(l)})")
        tq = self._pos(c, m.get("pos", "decision"))
        groups, qi = self._entry_groups(c, m.get("entries"), m.get("queried"), tq)
        if stat in KEY_STATS and any(len(g) != 1 for g in groups):
            raise self._lab_error(f"stat {stat!r} needs one position per entry group")
        return l, h, groups, qi, tq

    def _eval_head_stat(self, c, m, iv_sets, batch=8):
        """_eval_metric for a head-statistic metric: one forward per iv set over the context (no readout suffix), the
        layer's kernel arguments captured after the ivs, the statistic of head h averaged over the read positions."""
        l, h, groups, qi, tq = self._stat_plan(c, m)
        soft = self._kvsoft(l)
        names = ["p"] if soft else [n for n in KSITES[self.arch.kind[l]] if n not in ("o", "x")]
        sites = {f"k:{n}": [l] for n in names}
        vals = []
        for k in range(0, len(iv_sets), batch):
            chunk = iv_sets[k: k + batch]
            _, got = self._forward([c["ids"]] * len(chunk), chunk, capture=sites, lp_pos=[[]] * len(chunk))
            for j in range(len(chunk)):
                if soft:  # softmax attention: a = p at the query row
                    p = got["k:p"][l][j, h]  # [T, T]
                    r = []
                    for t in tq:
                        A = torch.stack([p[t, g].sum() for g in groups])
                        r.append({"share": A[qi] / A.sum().clamp_min(1e-30), "argmax": float(A.argmax() == qi), "a_q": A[qi]}[m["stat"]])
                    vals.append(float(np.mean([float(x) for x in r])))
                    continue
                cn = self._canon_layer(l, {n: got[f"k:{n}"][l][j: j + 1] for n in names if l in got[f"k:{n}"]})
                vals.append(float(np.mean([float(head_stats(cn, t, groups, qi, keys=m["stat"] in KEY_STATS, bounds=m["stat"] in BOUND_STATS)[0][m["stat"]][h])
                                           for t in tq])))
        return vals

    def _selectors(self, l):
        """{'selectors': ...} for a Mamba2 layer (one C_t per group shared by its heads), {} otherwise."""
        if self.arch.kind[l] != "ssd":
            return {}
        G = self.arch.mixer[l].n_groups
        return {"selectors": {"n": G, "heads_per_selector": self.H // G, "selector_of_head": f"head // {self.H // G}",
                              "note": f"ngroups={G}: the {self.H // G} heads of a group read with one shared query C_t (and one write "
                                      f"key direction B_j); per-head statistics differ only through each head's Δ scaling and decay. "
                                      f"Count independent selectors (groups x layers), not heads."}}

    def op_head_stats(self, ctxs, layers="all", entries: list | None = None, queried=None, query="decision", keys: bool = True,
                      bounds: bool = True, recon: bool = True, ivs: list | None = None, batch: int = 16, iters: int = 100,
                      block_bytes: float = 2e9, partition: bool = False):
        """Batched key-geometry capture over many contexts: one forward per `batch` contexts with every listed layer's kernel
        arguments captured and kept on the device, the effective keys of all rows computed together (no per-row loop, no host
        masks), and per (context, layer, head) the head_stats columns at one read position (`query`, default the last token)
        over `entries` (one spec per group, resolved in each context, so span names follow each context's spans; groups
        must have the same sizes in every context) with `queried` (an int, or one int per context). ctxs: names or a list.
        Saves `array` (.npz: each statistic [N, L, H], `t` [N], `entry_pos` [N, P], `queried` [N], `layers`, and with
        recon=true `recon_rel_err` [N, L, H] = ||sum_j a_{t,j} v_j (+ D x_t on Mamba2) - o_t|| / ||o_t|| over every stored
        entry), and with keys=true `array_keys` [N, L, H, P, dk] (the entries' effective keys k~_j(t), group order) and
        `array_q` [N, L, H, dk] (canonical q_t). bounds=true adds S_obs and tilt (one convex solve per (item, layer, head),
        float64 on the CPU at the end; W7law's solver, `iters` polish steps). ivs=[...] apply to every context (resolved
        per context); ivs=[[...], [...], ...] (one iv list per context, aligned with ctxs) give each context its own, e.g. a
        per-pair `src` (q swap / head patch from that context's partner) in one call. Mamba2: `selectors` (ngroups = 1: one query per layer). Layers run in blocks stacked on the row axis (one
        effective-key carry per block; `block_bytes` bounds its device memory); the small per-head key problems (or_share,
        rho, the query geometry) run on the CPU. Returns the timing split and the top heads by mean share. layers=[...] all softmax
        (the fla transformer, a hybrid's softmax layers): share / argmax / a_q / mass from the attention p (`_head_stats_soft`).
        layers="all" means every recurrent layer. partition=true (needs recon=true) adds the read split by position group from
        the same effective keys: `part_abs_a` [N, L, H, 3] = sum |a_{t,j}| and `part_av` [N, L, H, 3, dv] = sum a_{t,j} v_j over
        (the queried group's positions, the other groups' positions, every other position j <= t); the three part_av sum to
        o_t (Mamba2: o_t - D x_t)."""
        import time as _time

        t0 = _time.time()
        if partition and not recon:
            raise self._lab_error("partition=true needs recon=true (it splits the reconstruction's read)")
        names = [ctxs] if isinstance(ctxs, str) else list(ctxs)
        cs = [self._get_ctx(n) for n in names]
        N = len(cs)
        if not N:
            raise self._lab_error("ctxs must name at least one context")
        Ls = [l for l in range(self.L) if self.arch.kind[l] in RECURRENT] if layers == "all" else [int(x) for x in layers]
        soft = bool(Ls) and all(0 <= l < self.L and self._kvsoft(l) for l in Ls)  # softmax layers (kvmask): share / argmax / a_q from p
        if not soft and (not Ls or any(not 0 <= l < self.L or self.arch.kind[l] not in RECURRENT for l in Ls)):
            bad = next((l for l in Ls if 0 <= l < self.L and self.arch.kind[l] not in RECURRENT), None)
            raise self._lab_error(arch.refusal(self.arch, "head_stats", "kernel", bad) if bad is not None else f"layers out of range (0..{self.L - 1})")
        per_ctx = isinstance(ivs, list) and len(ivs) > 0 and all(x is None or isinstance(x, list) for x in ivs)
        if per_ctx and len(ivs) != N:
            raise self._lab_error(f"ivs: one iv list for every context, or one list per context ({N}), got {len(ivs)} lists")
        civs = list(ivs) if per_ctx else [ivs] * N
        qis = [queried] * N if isinstance(queried, int) or queried is None else [int(x) for x in queried]
        if len(qis) != N:
            raise self._lab_error(f"queried: one int, or one per context ({N}), got {len(qis)}")
        ts, plans = [], []
        for c, qi in zip(cs, qis):
            tq = self._pos(c, query)
            if len(tq) != 1:
                raise self._lab_error(f"head_stats reads at one position per context; query={query!r} gives {len(tq)} in {c['name']!r}")
            groups, qi = self._entry_groups(c, entries, qi, tq)
            ts.append(tq[0])
            plans.append(groups)
        sizes = [len(g) for g in plans[0]]
        if any([len(g) for g in gs] != sizes for gs in plans):
            raise self._lab_error("entry groups must have the same sizes in every context")
        gidx, o = [], 0
        for n in sizes:
            gidx.append(list(range(o, o + n)))
            o += n
        epos = [[p for g in gs for p in g] for gs in plans]  # [N, P], group order
        single = all(n == 1 for n in sizes)
        if soft:
            return self._head_stats_soft(names, cs, Ls, civs, plans, qis, ts, batch, t0)
        kind = self.arch.kind[Ls[0]]
        sites = [n for n in KSITES[kind] if n != "x" and (recon or n != "o")]
        dev = self.device
        stats, Ks, Qs, K0, rec = {}, [], [], [], []
        tf = ts_ = 0.0
        for s0 in range(0, N, batch):
            sl = slice(s0, s0 + batch)
            rows, riv = [c["ids"] for c in cs[sl]], [self._resolve_ivs(c, v) for c, v in zip(cs[sl], civs[sl])]
            a0 = _time.time()
            with self._kernel_keep():
                _, got = self._forward(rows, riv, capture={f"k:{n}": Ls for n in sites}, lp_pos=[[]] * len(rows))
            if dev.startswith("cuda"):
                torch.cuda.synchronize()
            a1 = _time.time()
            tt = torch.tensor(ts[sl], device=dev)
            P = torch.tensor(epos[sl], device=dev)
            qv = torch.tensor(qis[sl], device=dev)
            nb = len(rows)
            cns = [tuple(x.to(dev) for x in self._canon_layer(l, {n: got[f"k:{n}"][l] for n in sites if l in got[f"k:{n}"]})) for l in Ls]
            T, dk = cns[0][1].shape[2], cns[0][1].shape[3]
            per_layer = nb * self.H * (T if recon else P.shape[1]) * dk * (8 if kind == "ssd" else 4) * 4  # the carry and its temporaries
            Lb = max(1, int(block_bytes // max(per_layer, 1)))
            per = {}
            for b0 in range(0, len(Ls), Lb):  # a block of layers stacked on the row axis: one carry for all of them
                bl = list(range(b0, min(b0 + Lb, len(Ls))))
                cn = tuple(torch.cat([cns[i][j] for i in bl]) for j in range(6))
                nl = len(bl)
                tb, Pb, qb = tt.repeat(nl), P.repeat(nl, 1), qv.repeat(nl)
                ar = torch.arange(nl * nb, device=dev)
                qt = cn[0].transpose(1, 2)[ar, tb]  # [nl * nb, H, dk]
                if recon:  # every stored entry's effective key: the entries' keys and the reconstruction from one carry
                    allp = torch.arange(T, device=dev)[None].expand(nl * nb, T).minimum(tb[:, None])
                    Ka = eff_keys_rows(cn, tb, allp)  # [nl * nb, H, T, dk]
                    a = (Ka * qt[:, :, None]).sum(-1) * (torch.arange(T, device=dev)[None] <= tb[:, None])[:, None]
                    ov = (a[..., None] * cn[2]).sum(2)  # [nl * nb, H, dv]
                    if kind == "ssd":
                        D = torch.stack([self.arch.mixer[Ls[i]].D.float() for i in bl]).repeat_interleave(nb, 0)  # [nl * nb, H]
                        ov = ov + D[..., None] * cn[2].transpose(1, 2)[ar, tb]
                    o_t = torch.cat([got["k:o"][Ls[i]].to(dev)[torch.arange(nb, device=dev), tt].float() for i in bl]).reshape(ov.shape)
                    per.setdefault("_recon", []).append((ov - o_t).norm(dim=-1) / o_t.norm(dim=-1).clamp_min(1e-30))
                    if partition:  # [rows, 3, T] masks: queried group / other groups / the rest (j <= t; a is 0 past t)
                        gid = torch.tensor([g for g, ix in enumerate(gidx) for _ in ix], device=dev)
                        isq = torch.zeros(nl * nb, T, dtype=torch.bool, device=dev).scatter_(1, Pb, gid[None] == qb[:, None])
                        ing = torch.zeros(nl * nb, T, dtype=torch.bool, device=dev).scatter_(1, Pb, True)
                        M = torch.stack([isq, ing & ~isq, ~ing], 1).float()
                        per.setdefault("part_abs_a", []).append(torch.einsum("rht,rgt->rhg", a.abs(), M))
                        per.setdefault("part_av", []).append(torch.einsum("rht,rgt,rhtd->rhgd", a, M, cn[2]))
                    Kt = Ka.gather(2, Pb[:, None, :, None].expand(nl * nb, Ka.shape[1], Pb.shape[1], dk))  # the entries' rows
                    del Ka, a, ov
                else:
                    Kt = eff_keys_rows(cn, tb, Pb)
                k0q = cn[1].transpose(1, 2)[ar, Pb.gather(1, qb[:, None])[:, 0]].norm(dim=-1) if single else None  # [nl * nb, H]
                for n, x in group_stats(Kt, qt, gidx, qb, k0q, keys=keys, bounds=False).items():
                    per.setdefault(n, []).append(x)
                per.setdefault("_K", []).append(Kt)
                per.setdefault("_q", []).append(qt)
                if k0q is not None:
                    per.setdefault("_k0", []).append(k0q)
                del cn
            del cns
            for n, x in per.items():  # [L * nb, ...] in layer-major order -> [nb, L, ...] on the host
                x = torch.cat(x).cpu()
                x = x.view(len(Ls), nb, *x.shape[1:]).transpose(0, 1)
                aux = {"_K": Ks, "_q": Qs, "_k0": K0, "_recon": rec}
                (aux[n] if n in aux else stats.setdefault(n, [])).append(x)
            del got
            tf += a1 - a0
            ts_ += _time.time() - a1
        out = {n: torch.cat(x).numpy() for n, x in stats.items()}
        K, Q = torch.cat(Ks), torch.cat(Qs)  # [N, L, H, P, dk], [N, L, H, dk]
        tb = 0.0
        if keys and single and bounds:
            b0 = _time.time()
            L_, H_ = K.shape[1], K.shape[2]
            k0 = torch.cat(K0)
            qq = torch.tensor(qis)[:, None].expand(N, L_).reshape(-1)
            g = query_geometry(K.reshape(N * L_, H_, *K.shape[3:]), Q.reshape(N * L_, H_, -1), qq, k0.reshape(N * L_, H_), bounds=True, iters=iters)
            for n in ("S_obs", "tilt"):
                out[n] = g[n].view(N, L_, H_).numpy()
            tb = _time.time() - b0
        stem = f"head_stats_{names[0]}_n{N}"
        extra = {"t": np.array(ts), "entry_pos": np.array(epos), "queried": np.array(qis), "layers": np.array(Ls)}
        if rec:
            extra["recon_rel_err"] = torch.cat(rec).numpy()
        p = self.workdir / "arrays" / f"{stem}_{int(_time.time() * 1000) % 10**8}.npz"
        np.savez(p, **out, **extra)
        res = {"n": N, "layers": Ls, "stats": sorted(out), "entry_pos_first": epos[0], "array": str(p.resolve()),
               **self._selectors(Ls[0])}
        if keys:
            res["array_keys"] = self._save(K.numpy(), f"{stem}_keys")
            res["array_q"] = self._save(Q.numpy(), f"{stem}_q")
        if rec:
            res["recon_rel_err_max"] = float(np.nanmax(extra["recon_rel_err"]))
        sh = out["share"].mean(0)  # [L, H]
        top = np.argsort(-sh, axis=None)[:15]
        res["top_share"] = [[Ls[i // sh.shape[1]], int(i % sh.shape[1]), round(float(sh.flat[i]), 4)] for i in top]
        if "gamma_obs" in out:
            res["nan_frac"] = float(np.isnan(out["gamma_obs"]).mean())
        tot = _time.time() - t0
        res["timing"] = {"forward_s": round(tf, 3), "stats_s": round(ts_, 3), "bounds_s": round(tb, 3), "total_s": round(tot, 3),
                         "per_item_s": round(tot / N, 4), "per_item_capture_s": round((tf + ts_) / N, 4)}
        return res

    def _head_stats_soft(self, names, cs, Ls, civs, plans, qis, ts, batch, t0):
        """head_stats on softmax layers run by kvmask.attend (the fla transformer, a hybrid's softmax layers): per (context,
        layer, head) the attention p at the read position summed per entry group, A_g; share = A_q / sum_g A_g, argmax
        (A_q is the largest), a_q = A_q, mass = sum_g A_g (the entries' part of the row). The same numbers as the
        head-statistic metric's softmax branch. Saves an .npz of [N, L, H] statistics (NaN past a layer's heads)."""
        import time as _time

        N, H = len(cs), max(self._nh(l) for l in Ls)
        out = {n: np.full((N, len(Ls), H), np.nan, np.float32) for n in ("share", "argmax", "a_q", "mass")}
        tf = 0.0
        for s0 in range(0, N, batch):
            sl = slice(s0, s0 + batch)
            rows, riv = [c["ids"] for c in cs[sl]], [self._resolve_ivs(c, v) for c, v in zip(cs[sl], civs[sl])]
            a0 = _time.time()
            _, got = self._forward(rows, riv, capture={"k:p": Ls}, lp_pos=[[]] * len(rows))
            tf += _time.time() - a0
            for j in range(len(rows)):
                i, t = s0 + j, ts[s0 + j]
                for li, l in enumerate(Ls):
                    p = got["k:p"][l][j][:, t]  # [H_l, T]
                    A = torch.stack([p[:, g].sum(-1) for g in plans[i]], -1)  # [H_l, G]
                    nh, q = A.shape[0], qis[i]
                    out["share"][i, li, :nh] = (A[:, q] / A.sum(-1).clamp_min(1e-30)).numpy()
                    out["argmax"][i, li, :nh] = (A.argmax(-1) == q).float().numpy()
                    out["a_q"][i, li, :nh] = A[:, q].numpy()
                    out["mass"][i, li, :nh] = A.sum(-1).numpy()
            del got
        epos = [[p for g in gs for p in g] for gs in plans]
        p = self.workdir / "arrays" / f"head_stats_soft_{names[0]}_n{N}_{int(_time.time() * 1000) % 10**8}.npz"
        np.savez(p, **out, t=np.array(ts), entry_pos=np.array(epos), queried=np.array(qis), layers=np.array(Ls))
        sh = np.nan_to_num(out["share"].mean(0), nan=-1.0)  # [L, H]
        top = np.argsort(-sh, axis=None)[:15]
        tot = _time.time() - t0
        return {"n": N, "layers": Ls, "kind": "softmax", "stats": sorted(out), "entry_pos_first": epos[0], "array": str(p.resolve()),
                "top_share": [[Ls[k // H], int(k % H), round(float(sh.flat[k]), 4)] for k in top],
                "timing": {"forward_s": round(tf, 3), "total_s": round(tot, 3), "per_item_s": round(tot / N, 4)}}

    # ------------------------------------------------------------------ sweeps
    @staticmethod
    def _groups(entries):
        """entries -> list of entry specs; {"groups": [spec, ...]} removes each group separately (each at its own 'end')."""
        return list(entries["groups"]) if isinstance(entries, dict) and "groups" in entries else [entries]

    def op_state_sweep(self, ctx: str, entries, at="end", layers="all", per_head: bool = False, sets: dict | None = None,
                       mode: str = "remove", metric: dict | None = None, seed: int = 0, top: int = 15):
        """ablate_sweep's shape for state entry removal (iv kind 'state', see _resolve_state_iv): the metric change (edited -
        clean) of removing the entries written at `entries` (span name | list of positions / spans | {"range": [s, e]} |
        {"groups": [spec, ...]}: each group removed separately, W1's 'seven other pairs') from the state of one layer at a time
        (default), of every (layer, head) (per_head=true; saves [layers, heads]), or of each named layer set jointly
        (sets={"SEL": [14], "LATE": [15, 16]}). at='end': right after the entries (post-pair removal); at=<position>: the
        propagated removal, read from that position on; mode='rand': the removed content replaced by random matrices of the same
        norm. Also `do_t_rel_err` on the first edited layer: the change of that layer's kernel output at the readout position
        against -sum_J a_{t,j} v_j from its implicit attention (delta / DPLR layers, mode remove, readout after `at`; ~1e-7 in fp32).
        fla transformer layers: key masks (the keys leave the softmax of every query >= at), no check."""
        c = self._get_ctx(ctx)
        m = self._metric(c, metric)
        Ls = list(range(self.L)) if layers == "all" else [int(x) for x in layers]
        groups = self._groups(entries)

        def mk(l, heads=None):
            return [{"kind": "state", "layer": int(l), "entries": g, "at": at, "heads": heads, "mode": mode, "seed": seed} for g in groups]
        base = self._eval_metric(c, m, [[]])[0]
        out = {"clean": base, "mode": mode}
        if sets:
            d = np.array(self._eval_metric(c, m, [self._resolve_ivs(c, [iv for l in ls for iv in mk(l)]) for ls in sets.values()], batch=16)) - base
            out.update(sets={k: self._rd(x, 4) for k, x in zip(sets, d)}, **self._reuse_report())
            first = min(int(l) for ls in sets.values() for l in ls)
        elif per_head:
            pairs = self._head_units(Ls)
            d = np.array(self._eval_metric(c, m, [self._resolve_ivs(c, mk(l, [h])) for l, h in pairs], batch=16)) - base
            o = np.argsort(-np.abs(d))[:top]
            out.update(layers=Ls, top=[[pairs[i][0], pairs[i][1], self._rd(d[i], 4)] for i in o],
                       array=self._save(self._head_grid(Ls, pairs, d), f"state_heads_{ctx}"), **self._reuse_report())
            first = Ls[0]
        else:
            d = np.array(self._eval_metric(c, m, [self._resolve_ivs(c, mk(l)) for l in Ls], batch=16)) - base
            o = np.argsort(-np.abs(d))[:top]
            out.update(layers=Ls, change=[self._rd(x, 4) for x in d], top=[[Ls[i], self._rd(d[i], 4)] for i in o],
                       array=self._save(d, f"state_layers_{ctx}"), **self._reuse_report())
            first = Ls[0]
        out["do_t_rel_err"] = self._do_t_check(c, m, first, mk(first), mode)
        return out

    def _do_t_check(self, c, m, l, ivs, mode):
        """Relative error of the first edited layer's kernel-output change at the readout position against -sum_J a_{t,j} v_j."""
        if mode != "remove" or "probe" in m or "stat" in m or self.arch.kind[l] not in ("delta", "dplr"):
            return None
        rows, pos, _ = self._readout_plan(c, m)
        ids, t = rows[0], pos[0][0]
        riv = self._resolve_ivs(c, ivs)
        if not riv or any(iv["P"] > t for iv in riv):
            return None
        sites = {f"k:{n}": [l] for n in KSITES[self.arch.kind[l]]}
        # clean and edited in separate batch-1 forwards: on some GPUs (MI210) a row's result depends on its place in the batch at
        # ~1e-6 relative, which would swamp the ~1e-7 identity (the removed read is ~1 % of o)
        _, got = self._forward([ids], [[]], capture=sites, lp_pos=[[]])
        _, ed = self._forward([ids], [riv], capture={"k:o": [l]}, lp_pos=[[]])
        cap = {n: got[f"k:{n}"][l][:1] for n in KSITES[self.arch.kind[l]] if l in got[f"k:{n}"]}
        cn = self._canon_layer(l, cap)
        a = arch_ia(cn, t)[0]  # [H, t+1]
        pred = torch.zeros_like(got["k:o"][l][0, t])
        for iv in riv:
            pred = pred - torch.einsum("hj,hjv->hv", a[:, iv["J"]], cn[2][0][:, iv["J"]])
        act = ed["k:o"][l][0, t] - got["k:o"][l][0, t]
        return float((act - pred).norm() / (pred.norm() + 1e-12))

    def op_conv_sweep(self, ctx: str, arg: str = "k", taps: list | None = None, pos="decision", layers="all", input: str = "clean",
                      heads: list | None = None, metric: dict | None = None, top: int = 15):
        """The W2b / X4 tap table: for every layer (one at a time) and conv tap, the metric change (edited - clean) when the
        kernel argument `arg` (q | k | v) at pos is recomputed with that short-conv tap zeroed (iv kind 'conv_tap'; taps -3 .. 0,
        -3 the oldest of the four, 0 the current token; RWKV-7: arg k, tap -1 only). input='clean': the clean layer input of the
        context (default), 'live': the running forward's. Also `tap_none_max_abs`: the largest metric change with no tap zeroed
        (the recomputation itself must change nothing). Saves [layers, taps]."""
        c = self._get_ctx(ctx)
        m = self._metric(c, metric)
        Ls = list(range(self.L)) if layers == "all" else [int(x) for x in layers]
        dplr = any(self.arch.kind[l] == "dplr" for l in Ls)
        taps = [int(t) for t in taps] if taps is not None else ([-1] if dplr else [-3, -2, -1, 0])
        base = self._eval_metric(c, m, [[]])[0]
        cs = [(l, tp) for l in Ls for tp in [*taps, None]]
        ivs = [[{"kind": "conv_tap", "layer": l, "arg": arg, "tap": tp, "pos": pos, "heads": heads, "input": input}] for l, tp in cs]
        d = np.array(self._eval_metric(c, m, [self._resolve_ivs(c, i) for i in ivs], batch=16)) - base
        tab = {k: x for k, x in zip(cs, d)}
        arr = np.array([[tab[(l, tp)] for tp in taps] for l in Ls])
        o = np.argsort(-np.abs(arr), axis=None)[:top]
        return {"clean": base, "arg": arg, "input": input, "layers": Ls, "taps": taps, "array": self._save(arr, f"conv_{arg}_{ctx}"),
                "table": {str(tp): [round(float(tab[(l, tp)]), 4) for l in Ls] for tp in taps},
                "top": [[Ls[i // len(taps)], taps[i % len(taps)], round(float(arr.flat[i]), 4)] for i in o],
                "tap_none_max_abs": float(max(abs(tab[(l, None)]) for l in Ls)), **self._reuse_report()}


def arch_ia(cn, t):
    """Implicit attention row t of a canonical layer (xarch._ia): [1, H, t + 1], o_t = sum_j a_j v_j."""
    from .recurrent import xarch

    return xarch._ia(cn, t)


HEAD_STATS = ("share", "argmax", "a_q", "cos_q", "contrast", "ret_q", "or_share", "rho", "gamma_obs", "load_mean", "S_obs", "tilt")
KEY_STATS = ("ret_q", "or_share", "rho", "gamma_obs", "load_mean", "S_obs", "tilt")  # need one position per entry group
BOUND_STATS = ("S_obs", "tilt")  # one convex solve per (item, head) (w7law.frontier): computed only where asked


def ssd_canon(cap, H):
    """HF Mamba2 captures (k:q = C [B, T, G, N], k:k = B, k:v = x [B, T, H, P], k:dt = Δ, k:g = Δ A) -> the canonical
    diagonal (SSD) tuple (q = C_t, k = Δ_t B_t, v = x_t, d = e^{Δ_t A}, u = w = 0), each [B, H, T, *] fp32 (z9hooks.mamba_canon;
    the groups' C / B are repeated over their heads). o_t = sum_j a_{t,j} v_j + D x_t."""
    C, Bm, x, dt, g = (cap[n].float() for n in ("q", "k", "v", "dt", "g"))
    rep = H // C.shape[2]
    q = C.repeat_interleave(rep, 2).transpose(1, 2)
    k = (Bm.repeat_interleave(rep, 2) * dt[..., None]).transpose(1, 2)
    d = g.exp().transpose(1, 2)[..., None].expand_as(k)
    z = torch.zeros_like(k)
    return q, k, x.transpose(1, 2), d, z, z


def eff_keys_rows(cn, t, pos):
    """Effective keys k~_j(t_n) = A_{t_n} ... A_{j+1} k_j for every row n of a batched canonical layer (tensors [N, H, T, *]),
    read positions t [N], entry positions pos [N, P] (each <= t_n) -> [N, H, P, dk] on the layer's device (no host masks).
    Diagonal transitions (u = w = 0: Mamba2) use the closed form k_j prod_{i=j+1..t} d_i in float64; the others the
    step-by-step carry, masked per row."""
    q, k, v, d, u, w = cn
    dev = k.device
    t = torch.as_tensor(t, device=dev).long().view(-1)
    pos = torch.as_tensor(pos, device=dev).long().view(t.shape[0], -1)
    ar = torch.arange(t.shape[0], device=dev)
    x = k.transpose(1, 2)[ar[:, None], pos].transpose(1, 2)  # [N, H, P, dk]
    if not (bool(u.any()) or bool(w.any())):
        dd = d[..., :1] if d.stride(-1) == 0 else d  # Mamba2's decay is one scalar per head and token
        cs = torch.log(dd.double().clamp_min(1e-300)).cumsum(2).transpose(1, 2)  # [N, T, H, dk | 1]
        ct, cj = cs[ar, t], cs[ar[:, None], pos].transpose(1, 2)  # [N, H, dk|1], [N, H, P, dk|1]
        return (x.double() * torch.exp(ct[:, :, None] - cj)).to(x.dtype)
    x = x.clone()
    for i in range(int(pos.min()) + 1, int(t.max()) + 1):
        xn = d[:, :, i, None] * x + u[:, :, i, None] * (x * w[:, :, i, None]).sum(-1, keepdim=True)
        x = torch.where(((i > pos) & (i <= t[:, None]))[:, None, :, None], xn, x)
    return x


def eff_keys(cn, t, pos):
    """Effective keys k~_j(t) = A_t ... A_{j+1} k_j of the entries at positions pos (each <= t) of a canonical layer
    (batch row 0): [H, P, dk] (oracle.eff_keys), on the layer's device."""
    return eff_keys_rows(tuple(x[:1] for x in cn), [int(t)], [[int(p) for p in pos]])[0]


def query_geometry(K8, qt, qi, k0q=None, bounds=False, iters=100):
    """The realised query in the span of G single-entry effective keys K8 [N, H, G, dk] (q_t [N, H, dk], queried group qi
    [N], the queried entry's written-key norm k0q [N, H]), in W7law's coordinates (recurrent/w7law.py: keys scaled so
    ||k~_q|| = 1, q's in-span part written x = u + z with u the unit queried key, z ⟂ u, a_q = 1):
      gamma_obs  |cos(P_K q_t, k~_q)|, the in-span alignment (1 = the matched filter, share = or_share)
      load_mean  <z, k̄>, k̄ the unit mean of the other entries' effective keys (< 0: the query is tilted
                 away from what the other keys share)
    and with bounds=True
      S_obs      S(gamma_obs): the max share over queries at the realised alignment (w7law.frontier, from the realised z)
      tilt       τ = (share - or_share) / (S_obs - or_share): 0 = matched filter, 1 = the best query at that alignment
                 (NaN where S_obs - or_share < 1e-6)
    NaN where the queried entry is erased (||k~_q|| <= 1e-6 ||k_q||, W7law's rule). Solved in float64 on the CPU (8x8
    problems: LAPACK beats the GPU's batched solvers). -> {name: [N, H]} fp32 on K8's device."""
    from .recurrent import w7law as W7

    N, H, G, dk = K8.shape
    qi = torch.as_tensor(qi).long().view(-1).expand(N).cpu()
    Kf, qf, qif = K8.reshape(N * H, G, dk).double().cpu(), qt.reshape(N * H, dk).double().cpu(), qi.repeat_interleave(H)
    Kc, Qb, kq = W7.coords(Kf, qif)
    degen = (kq <= 1e-300) | ~torch.isfinite(Kf).all(-1).all(-1)
    if k0q is not None:
        degen = degen | (kq <= W7.DEGEN * k0q.reshape(-1).double().cpu().clamp_min(1e-300))
    if degen.any():  # solve the erased problems on a harmless dummy key set; NaN below
        Kf = Kf.clone()
        Kf[degen] = torch.eye(G, dk, dtype=Kf.dtype)
        Kc, Qb, _ = W7.coords(Kf, qif)
    z, gam, x = W7.query_coords(Qb, qf, Kc, qif)
    u, _, _, m = W7._cw(Kc, qif)
    kbar = torch.nn.functional.normalize((Kc * m[..., None]).sum(1), dim=-1)
    out = {"gamma_obs": gam, "load_mean": (z * kbar).sum(-1)}
    if bounds:
        S, _ = W7.frontier(Kc, qif, gam, z0=(z,), iters=iters)
        sh, orr = W7.share_of(Kc, x, qif), W7.share_of(Kc, u, qif)
        den = S - orr
        out["S_obs"] = S
        out["tilt"] = torch.where(den > 1e-6, (sh - orr) / den.clamp_min(1e-300), torch.full_like(den, float("nan")))
    nan = torch.tensor(float("nan"), dtype=torch.float64)
    return {n: torch.where(degen, nan, v).float().view(N, H).to(K8.device) for n, v in out.items()}


def group_stats(Kt, qt, gidx, qi, k0q=None, keys=True, bounds=False, iters=100):
    """head_stats' statistics for N rows at once: effective keys Kt [N, H, P, dk], queries q_t [N, H, dk], entry groups as
    index lists into P (the same for every row), queried group qi (int or [N]), k0q [N, H] the queried entry's written-key
    norm (ret_q and the degeneracy rule) -> {name: [N, H]} on Kt's device (definitions: head_stats)."""
    N, H, P, dk = Kt.shape
    G = len(gidx)
    qi = torch.as_tensor(qi, device=Kt.device).long().view(-1).expand(N)
    sel = lambda X: X.gather(-1, qi[:, None, None].expand(N, H, 1))[..., 0]  # noqa: E731  [N, H, G] -> the queried group
    a = (Kt * qt[:, :, None]).sum(-1)  # [N, H, P]
    cos = a / (Kt.norm(dim=-1) * qt.norm(dim=-1)[..., None] + 1e-12)
    A = torch.stack([a[..., g].abs().sum(-1) for g in gidx], -1)  # [N, H, G]
    C = torch.stack([cos[..., g].mean(-1) for g in gidx], -1)
    Cq = sel(C)
    out = {"share": sel(A) / A.sum(-1).clamp_min(1e-30), "argmax": (A.argmax(-1) == qi[:, None]).float(),
           "a_q": sel(torch.stack([a[..., g].sum(-1) for g in gidx], -1)), "cos_q": Cq, "contrast": Cq - (C.sum(-1) - Cq) / (G - 1)}
    if keys and all(len(g) == 1 for g in gidx):  # small [N, H, G, dk] problems: on the CPU (batched QR on a GPU loops per matrix)
        dev = Kt.device
        K8, qc = Kt[:, :, [g[0] for g in gidx]].double().cpu(), qi.cpu()  # [N, H, G, dk]; float64: decayed keys reach ~1e-30
        iq = qc[:, None, None, None].expand(N, H, 1, dk)
        kq = K8.gather(2, iq)[:, :, 0]
        if k0q is not None:
            out["ret_q"] = kq.norm(dim=-1).to(dev) / k0q.clamp_min(1e-30)
        ao = (K8 * kq[:, :, None]).sum(-1).abs()  # the oracle query's a over the groups
        out["or_share"] = (ao.gather(-1, qc[:, None, None].expand(N, H, 1))[..., 0] / ao.sum(-1).clamp_min(1e-30)).to(dev)
        kn = torch.nn.functional.normalize(K8, dim=-1)
        oth = torch.tensor([[j for j in range(G) if j != i] for i in qc.tolist()])  # [N, G-1]
        Q, _ = torch.linalg.qr(kn.gather(2, oth[:, None, :, None].expand(N, H, G - 1, dk)).transpose(-1, -2))  # the others' span
        un = kn.gather(2, iq)[:, :, 0]
        out["rho"] = (un - (Q @ (Q.transpose(-1, -2) @ un[..., None]))[..., 0]).norm(dim=-1).to(dev)
        out.update(query_geometry(K8, qt, qc, None if k0q is None else k0q.cpu(), bounds=bounds, iters=iters))
        out = {n: x.to(dev, torch.float32) for n, x in out.items()}
    return out


def head_stats(cn, t, groups, qi, keys=True, bounds=True):
    """Per-head statistics of the read at t over entry groups (lists of positions <= t; group qi is the queried one) of a
    canonical layer (batch row 0), from the effective keys (exact: a_{t,j} = <k~_j(t), q_t>):
      share     sum |a| over the queried group / sum over all groups (Z8 share8; the 'queried-entry share')
      argmax    1 if the queried group has the largest sum |a| (averaged over items: the argmax share)
      a_q       signed a summed over the queried group
      cos_q     mean cos(k~_j(t), q_t) over the queried group; contrast = cos_q - mean over the other groups of their mean
                cos (G2's selective contrast, Δcos)
    and, with keys=True and one position per group (the key-geometry law, Z8 / Z9 head_stats; W7law's coordinates):
      ret_q     ||k~_q(t)|| / ||k_q|| (retention of the queried entry; k_q the written key, beta k^ for the delta rule)
      or_share  the share the oracle query q = k~_q(t) would get (z8hooks.oracle_share)
      rho       ||component of the unit k~_q(t) outside the span of the other unit k~_j(t)|| (z8hooks.distinct)
      gamma_obs, load_mean (and with bounds=True S_obs, tilt): query_geometry
    -> ({name: [H] tensor}, K~ [H, P, dk] at the sorted union of the groups' positions, that position list). Runs on the
    layer's device."""
    pos = sorted({int(p) for g in groups for p in g})
    col = {p: i for i, p in enumerate(pos)}
    c1 = tuple(x[:1] for x in cn)
    Kt = eff_keys_rows(c1, [int(t)], [pos])  # [1, H, P, dk]
    k0q = c1[1][0][:, int(groups[qi][0])].norm(dim=-1)[None] if all(len(g) == 1 for g in groups) else None
    st = group_stats(Kt, c1[0][:, :, int(t)], [[col[int(p)] for p in g] for g in groups], qi, k0q, keys=keys, bounds=bounds)
    return {n: x[0] for n, x in st.items()}, Kt[0], pos
