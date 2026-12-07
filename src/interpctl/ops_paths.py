"""Path patching: sender components -> receiver inputs (feature 3)."""

from __future__ import annotations

import numpy as np
import torch

from . import arch, nnrun

CHUNK = 6  # senders per batched forward


class _Stop(Exception):
    pass


class PathOps:
    """Mixin for Engine (see engine.py for helpers: _pos, _forward, _with_ivs, _cached, _eval_metric, ...)."""

    # ------------------------------------------------------------------ parsing
    def _pp_senders(self, senders):
        from .engine import LabError

        out = []
        for s in senders:
            if isinstance(s, (list, tuple)) and len(s) == 2 and s[0] == "mlp":
                t = ("mlp", int(s[1]), None)
                if 0 <= t[1] < self.L:
                    self._mlp(t[1])  # LabError when the layer has no MLP
            elif isinstance(s, (list, tuple)) and len(s) == 2 and not isinstance(s[0], str):
                t = ("head", int(s[0]), int(s[1]))
            else:
                raise LabError(f"bad sender {s!r}: use [layer, head] or ['mlp', layer]")
            if not 0 <= t[1] < self.L or (t[0] == "head" and not 0 <= t[2] < self._nh(t[1])):
                raise LabError(f"sender {s!r} out of range (layers {self.L}, heads {self._nh(t[1]) if 0 <= t[1] < self.L else self.H})")
            if t not in out:
                out.append(t)
        if not out:
            raise LabError("no senders")
        return out

    def _pp_receivers(self, receivers):
        from .engine import LabError

        if receivers == "logits":
            receivers = ["logits"]
        out = []
        for r in receivers:
            if r == "logits":
                t = ("logits", self.L, 0)
            elif isinstance(r, (list, tuple)) and len(r) == 2 and r[0] == "mlp":
                if not 0 <= int(r[1]) < self.L:
                    raise LabError(f"receiver {r!r} out of range (layers {self.L})")
                self._mlp(int(r[1]))  # LabError when the layer has no MLP
                t = ("mlp", int(r[1]), 0)
            elif isinstance(r, (list, tuple)) and len(r) == 2 and r[0] == "mixer":
                if not 0 <= int(r[1]) < self.L:
                    raise LabError(f"receiver {r!r} out of range (layers {self.L})")
                self._need("input_norm", f"path_patch receiver {r!r}", int(r[1]))
                t = ("mixer", int(r[1]), 0)
            elif isinstance(r, (list, tuple)) and len(r) == 3 and r[2] in ("q", "k", "v"):
                l, h = int(r[0]), int(r[1])
                if not (0 <= l < self.L and 0 <= h < self._nh(l)):
                    raise LabError(f"receiver {r!r} out of range (layers {self.L}, heads {self._nh(l) if 0 <= l < self.L else self.H})")
                g = self._nh(l) // self.arch.kv[l]
                if self.arch.kind[l] != "softmax":
                    raise LabError(arch.refusal(self.arch, f"path_patch receiver {r!r}", "softmax", l,
                                                alt='["mixer", l] (the mixer\'s whole normed input) or head_sweep'))
                self._need("separate_qkv", f"path_patch receiver {r!r}", l, alt='["mixer", l] (the mixer\'s whole normed input) or head_sweep')
                self._need("input_norm", f"path_patch receiver {r!r}", l, alt='head_sweep')
                t = (r[2], l, h if r[2] == "q" else h // g)  # k / v are per KV head: the receiver is the whole KV group
            else:
                raise LabError(f"bad receiver {r!r}: use [layer, head, 'q'|'k'|'v'], ['mlp', layer], ['mixer', layer] or 'logits' "
                               f"(a list of receivers, e.g. [['mlp', 19], ['mlp', 20]])")
            if t not in out:
                out.append(t)
        if not out:
            raise LabError("no receivers")
        for t in out:
            if t[0] == "mixer" and any(u[0] in ("q", "k", "v") and u[1] == t[1] for u in out):
                raise LabError(f"receivers ['mixer', {t[1]}] and q/k/v of layer {t[1]} overlap: the mixer receiver already "
                               f"feeds the delta to every head's q/k/v (it would be counted twice); use one of them")
        return out

    def _pp_check(self, S, R, m):
        from .engine import LabError

        if any(r[0] == "logits" for r in R) and ("probe" in m or "stat" in m):
            raise LabError("receiver 'logits' needs a readout metric (a probe / head statistic reads an intermediate layer)")
        if any(r[0] == "logits" for r in R) and m.get("suffix"):
            raise LabError("receiver 'logits' needs a baked context (empty metric suffix): the direct path only reaches "
                           "context positions, so it cannot move the prediction of suffix tokens")
        if "probe" in m or "stat" in m:
            late = [r for r in R if r[1] > int(m["layer"])] + [s for s in S if s[1] > int(m["layer"])]
            if late:
                raise LabError(f"{'probe' if 'probe' in m else 'head statistic'} reads layer {m['layer']}: receivers/senders in "
                               f"later layers cannot affect it")
        bad = [s for s in S if s[1] >= self._pp_lim(R, s[0])]
        if bad:
            raise LabError(f"senders must come before every receiver (first layer not allowed: heads "
                           f"{self._pp_lim(R, 'head')}, MLPs {self._pp_lim(R, 'mlp')}; an MLP receiver also accepts "
                           f"head senders of its own layer); offending: "
                           f"{[[s[1], s[2]] if s[0] == 'head' else ['mlp', s[1]] for s in bad]}")

    def _pp_lim(self, R, site):
        """First layer a sender of this site can NOT be in: strictly before every q/k/v receiver's layer, before every
        MLP receiver's layer (head senders: up to and including it: the head's output is in the residual the MLP reads)."""
        return min([r[1] + (1 if (r[0] == "mlp" and site == "head") else 0) for r in R if r[0] != "logits"], default=self.L)

    # ------------------------------------------------------------------ mechanics
    def _pp_values(self, cs, cd, name_src, S, sender_pos):
        """Per sender: (site, layer, head, dst positions, src values [P, hd | d])."""
        dpos = self._pos(cd, sender_pos)
        spos = self._map_pos(cd, cs, dpos, sender_pos)
        pt = torch.tensor(dpos, device=self.device)
        out = []
        for site, l, h in S:
            if site == "head":
                v = self._cached(name_src, "head", l)[spos][:, h]
            else:
                v = self._cached(name_src, "mlp", l)[spos]
            out.append((site, l, h, pt, v.to(self.device)))
        return out

    def _pp_capture(self, cd, fz, rows, R, rpos, kvpos):
        """Step 1: run dst with every head/MLP output frozen to its clean value except the senders (replaced by src
        values, one sender set per batch row). An extra last row has no senders; for every receiver the function returns
        {key: [B, P, d]} = (sender row) - (that clean row) of the residual the receiver reads, i.e. the senders' direct
        delta (same batch, so src == dst cancels exactly). Keys: ("dq"|"dkv", l, 0): pre-norm input of layer l's
        attention at rpos / kvpos; ("mlp", l, 0): pre-norm residual at MLP l's input at rpos; ("logits", L, 0): final
        residual at rpos."""
        rows = list(rows) + [[]]
        B, T = len(rows), len(cd["ids"])
        has_logits = any(r[0] == "logits" for r in R)
        jq = max((r[1] for r in R if r[0] in ("q", "k", "v", "mixer")), default=-1)
        jm = max((r[1] for r in R if r[0] == "mlp"), default=-1)
        nh = self.L if has_logits else max(jq, jm + 1)  # heads of layers < nh are frozen (an MLP receiver's own layer too)
        nm = self.L if has_logits else max(jq, jm)  # MLPs of layers < nm are frozen (the last MLP receiver is read, not run)
        got = {}
        prog = nnrun.Prog(self)  # one forward, in forward order; it stops after the last value that is read

        def fhead(l):
            def fn(z):
                z[:] = fz["head"][l].to(z.dtype)
                zz = z.view(B, T, *self.arch.heads[l])
                for r, ov in enumerate(rows):
                    for site, ll, h, pt, v in ov:
                        if site == "head" and ll == l:
                            zz[r, pt, h] = v.to(z.dtype)
            return fn

        def fmlp(l):
            def fn(out):
                o = nnrun.act(out)  # RWKV-7's ffn returns (output, cache)
                o[:] = fz["mlp"][l].to(o.dtype)
                for r, ov in enumerate(rows):
                    for site, ll, h, pt, v in ov:
                        if site == "mlp" and ll == l:
                            o[r, pt] = v.to(o.dtype)
            return fn

        def capa(l, kinds, last):
            def fn(x):
                if "q" in kinds:
                    got[("dq", l, 0)] = x[:, rpos].clone()
                if "kv" in kinds:
                    got[("dkv", l, 0)] = x[:, kvpos].clone()
                if last:
                    return nnrun.STOP
            return fn

        def capm(l, last):
            def fn(x):
                got[("mlp", l, 0)] = x[:, rpos].clone()
                if last:
                    return nnrun.STOP
            return fn

        def final(out):
            got[("logits", self.L, 0)] = nnrun.act(out)[:, rpos].clone()
        for l in range(nh):
            prog.on_input(self._oproj(l), fhead(l))
        for l in range(nm):
            if self.arch.mlp[l] is not None:
                prog.on_output(self._mlp(l), fmlp(l))
        for l in sorted({r[1] for r in R if r[0] in ("q", "k", "v", "mixer")}):  # attention input, where the residual is normed
            kinds = {"q" if r[0] == "q" else "kv" for r in R if r[0] in ("q", "k", "v", "mixer") and r[1] == l}
            prog.on_input(self._ln_attn(l), capa(l, kinds, not has_logits and l == jq and jq > jm))
        for l in sorted({r[1] for r in R if r[0] == "mlp"}):  # the MLP's input is read where the residual is normed
            prog.on_input(self._ln_mlp(l), capm(l, not has_logits and jm >= jq and l == jm))
        if has_logits:
            prog.on_output(self.layers[self.L - 1], final)
        ids, mask = self._pad([cd["ids"]] * B)
        nnrun.forward(self, prog, input_ids=ids, attention_mask=mask)
        self.n_forward += 1
        return {k: v[:-1] - v[-1:] for k, v in got.items()}

    def _pp_run(self, cs, cd, m, name_src, groups, R, sender_pos, receiver_pos, kv_pos):
        """Metric value of the path-patched run for each sender group (list of sender tuples)."""
        fz = {"head": [self._cached(cd["name"], "head", l).to(self.device).to(self.hf.dtype).reshape(len(cd["ids"]), -1)
                       for l in range(self.L)],
              "mlp": [self._cached(cd["name"], "mlp", l).to(self.device).to(self.hf.dtype) if self.arch.mlp[l] is not None else None
                      for l in range(self.L)]}
        rpos = torch.tensor(self._pos(cd, receiver_pos), device=self.device)
        kvpos = torch.tensor(self._pos(cd, kv_pos), device=self.device)
        rps = 1 if ("probe" in m or "stat" in m or "logprobs" in m) else len(self._readout_plan(cd, m)[0])  # rows _eval_metric runs per set
        has_l = any(r[0] == "logits" for r in R)
        # one rule for every receiver: it reads the residual the patched run actually gives it (upstream receivers'
        # responses included) PLUS the senders' direct delta captured in step 1 (pre-norm residual space)
        vals = []
        for k0 in range(0, len(groups), CHUNK):
            chunk = groups[k0:k0 + CHUNK]
            rows = [self._pp_values(cs, cd, name_src, S, sender_pos) for S in chunk]
            caps = self._pp_capture(cd, fz, rows, R, rpos, kvpos)
            n = len(chunk)
            idx = torch.arange(n * rps, device=self.device) // rps
            xs = {}

            def rqkv(kind, l, idxs):
                p = rpos if kind == "q" else kvpos
                key = ("dq" if kind == "q" else "dkv", l, 0)
                proj = getattr(self._mix(l), {"q": "q_proj", "k": "k_proj", "v": "v_proj"}[kind])

                def fn(out):
                    ln, x = self._ln_attn(l), xs[l][:, p]
                    dx = ln.forward(x + caps[key][idx].to(x.dtype)) - ln.forward(x)  # change of the normed input (0 exactly if no delta)
                    hd = self._hd(l)
                    st = 2 * hd if kind == "q" and self._q_gated(l) else hd  # Qwen3.5: q_proj rows [q_h | gate_h] per head
                    for i in idxs:
                        out[:, p, i * st:i * st + hd] += torch.nn.functional.linear(
                            dx, proj.weight[i * st:i * st + hd]).to(out.dtype)
                return fn

            def rmix(l):
                def fn(h0):  # the mixer's whole normed input at kv_pos (every family: the mixer is opaque here)
                    ln, x = self._ln_attn(l), xs[l][:, kvpos]
                    dx = ln.forward(x + caps[("dkv", l, 0)][idx].to(x.dtype)) - ln.forward(x)
                    h = h0.clone()
                    h[:, kvpos] = h[:, kvpos] + dx.to(h.dtype)
                    return h
                return fn

            def rmlp(l):
                def fn(x):
                    x = x.clone()  # never in place: this tensor is also the residual stream
                    x[:, rpos] = x[:, rpos] + caps[("mlp", l, 0)][idx].to(x.dtype)
                    return x
                return fn

            def rlogits(out):
                h = nnrun.act(out)
                h[:, rpos] = h[:, rpos] + caps[("logits", self.L, 0)][idx].to(h.dtype)

            def add(prog):  # the receivers' rules, added to every forward _eval_metric makes below
                for l in sorted({r[1] for r in R if r[0] in ("q", "k", "v", "mixer")}):
                    prog.on_input(self._ln_attn(l), nnrun.store(xs, l, tensor=lambda z: z))
                for l in sorted({r[1] for r in R if r[0] == "mixer"}):
                    prog.on_input(self._mix(l), rmix(l))
                for kind, mod in (("q", "q_proj"), ("k", "k_proj"), ("v", "v_proj")):
                    for l in sorted({r[1] for r in R if r[0] == kind}):
                        prog.on_output(getattr(self._mix(l), mod), rqkv(kind, l, sorted({r[2] for r in R if r[0] == kind and r[1] == l})))
                for l in sorted({r[1] for r in R if r[0] == "mlp"}):
                    prog.on_input(self._ln_mlp(l), rmlp(l))
                if has_l:
                    prog.on_output(self.layers[self.L - 1], rlogits)
            with self._ambient_prog(add):
                vals += self._eval_metric(cd, m, [[] for _ in range(n)], batch=2 * n)
            caps = None  # free this chunk's captures before the next one
        return vals

    def _pp_setup(self, src, dst, receivers, metric):
        from .engine import LabError

        if self._sandwich_norms():  # head/MLP outputs are normalised before the residual add (Gemma 2)
            raise LabError("path patching assumes sender outputs add straight into the residual; this model normalises "
                           "them first (Gemma-2 sandwich norms), so path effects are not additive (measured on "
                           "Gemma-2-2B: all receivers 0.53 vs the plain head patch 0.26). Use head_sweep / ablate_sweep")
        cd, cs = self._get_ctx(dst), self._get_ctx(src)
        m = self._metric(cd, metric)
        R = self._pp_receivers(receivers)
        m_dst, m_src = self._eval_metric(cd, m, [[]])[0], self._eval_metric(cs, m, [[]])[0]
        return cd, cs, m, R, m_dst, m_src

    @staticmethod
    def _pp_rec(r):
        if r[0] == "logits":
            return {"kind": "logits"}
        if r[0] in ("mlp", "mixer"):
            return {"kind": r[0], "layer": r[1]}
        return {"kind": r[0], "layer": r[1], ("head" if r[0] == "q" else "kv_group"): r[2]}

    @staticmethod
    def _pp_name(s):
        return [s[1], s[2]] if s[0] == "head" else ["mlp", s[1]]

    # ================================================================== OPS
    def op_path_patch(self, src: str, dst: str, senders: list, receivers, sender_pos="all", receiver_pos="decision",
                      kv_pos="all", metric: dict | None = None):
        """Path patching (Wang et al. 2022): the part of the src -> dst effect that flows from the SENDERS to the
        RECEIVERS and nowhere else. senders = [[layer, head] | ["mlp", layer], ...] (patched jointly); receivers =
        [[layer, head, "q"|"k"|"v"] | ["mlp", layer] | ["mixer", layer], ...] and/or "logits" (e.g. receivers=[[17,1,"q"],[17,1,"k"],
        [17,1,"v"]] or [["mlp",19],["mlp",20]]).
        Step 1: run dst with the senders' outputs (heads: o_proj-input slice; MLPs: output) replaced by src's at
        sender_pos and every other head and MLP output frozen to dst's clean value; an extra row without senders is the
        reference. For each receiver the SENDERS' DIRECT DELTA is the difference of the residual it reads between the two
        rows (src == dst gives exactly 0). Step 2: run dst clean (everything responds freely) with the receivers
        patched, ONE RULE for all kinds: a receiver reads the residual the run actually gives it (the responses of
        upstream receivers included) plus the senders' direct delta, then does its normal computation:
        [l,h,"q"] at receiver_pos / [l,h,"k"|"v"] at kv_pos (default all): attention input norm(resid + delta) of layer l,
        projected; ["mlp", l] at receiver_pos (default "decision"; a position list or "all" also work): the MLP's input,
        post_attention_layernorm(resid after attention + delta), head senders in layer l itself are allowed (their output
        is in that residual), MLP senders must be earlier; ["mixer", l] (every family; the only attention-side receiver of
        recurrent / Mamba2 layers, whose q/k/v feed a causal conv or token shift): the mixer's whole normed input at kv_pos
        (default all) changes by ln_attn(x + delta) - ln_attn(x), added through a pre-hook on the mixer, so every head's
        q, k, v (and gates, state writes) of that layer see the delta; "logits": the final residual + delta -> final norm ->
        unembedding (direct path: no intermediate component recomputed; needs a baked context and a readout metric,
        for multi-token candidates only the first candidate token's prediction is reached). Mixing kinds is therefore a
        consistent union of paths: adding a receiver never removes a path, and an upstream receiver's effect reaches
        every later receiver (sender -> MLP 19 receiver -> q of layer 22 is included if both are receivers). Delta
        and response add in residual space before the (nonlinear) norms, so a joint number is exact for the paths
        defined by the receiver set, not a sum of the single-receiver numbers. Joint numbers include chains between
        the receivers and through freely running non-receiver components; a single receiver is a direct read only.
        Completeness (tested exactly): receivers = q/k/v of every head in all layers after the earliest sender (softmax
        layers; recurrent layers: ["mixer", l]) + every MLP (from the sender's own layer for head senders) + "logits",
        receiver_pos="all", kv_pos="all", equals the plain patch of the same senders at sender_pos. Returned "receivers" are
        dicts: {"kind": "q", "layer", "head"}, {"kind": "k"|"v", "layer", "kv_group"} (KV group index, not head),
        {"kind": "mlp"|"mixer", "layer"}, {"kind": "logits"}.
        With a probe metric, receivers/senders in layers above the probe layer raise a LabError.
        Returns m_dst, m_src, m_patched and recovery = (m_patched - m_dst) / (m_src - m_dst) (null if src and dst
        have equal metric); "effect" = m_patched - m_dst. The number is the effect carried by exactly those paths,
        not the sender's total effect (compare to head_sweep, which patches the sender and lets all downstream
        components respond). Senders must be in layers strictly before every receiver (LabError otherwise; except head
        senders of an MLP receiver's own layer).
        Caveats: (1) k and v are per KV head: a receiver [l, h, "k"|"v"] patches the whole KV group of head h (all
        query heads sharing it); q receivers are per query head. (2) All interventions act at context positions only
        (suffix tokens of an unbaked context are never patched; use a baked context so 'decision' is the position
        that forms the answer). (3) The path goes through other positions' components only via the receiver:
        a sender at sender_pos p only reaches the receiver_pos query via the receiver's k/v at p (and q if p is
        receiver_pos). (4) A non-receiver component never sees the senders' direct delta, it only carries what receivers did, so
        effects of different receivers are not additive in general. (5) In bf16 the metric is quantised (~0.25 logits
        on the 1.7B model), so recoveries below ~0.02-0.05 are noise; src==dst gave exactly 0 there. (6) Receiver 'logits' is the direct path only: a last-layer head sender
        does not feed the last MLP, so it differs from head_sweep (which lets that MLP respond); a last-layer MLP
        sender equals the plain MLP patch. Cost: one truncated forward (to the last receiver layer) + one metric forward pair."""
        cd, cs, m, R, m_dst, m_src = self._pp_setup(src, dst, receivers, metric)
        S = self._pp_senders(senders)
        self._pp_check(S, R, m)
        v = self._pp_run(cs, cd, m, src, [S], R, sender_pos, receiver_pos, kv_pos)[0]
        den = m_src - m_dst
        return {"m_dst": m_dst, "m_src": m_src, "m_patched": v, "effect": v - m_dst,
                "recovery": (v - m_dst) / den if abs(den) > 1e-6 else None,
                "senders": [self._pp_name(s) for s in S], "receivers": [self._pp_rec(r) for r in R]}

    def op_path_sweep(self, src: str, dst: str, receivers, senders="heads_before", sender_pos="all",
                      receiver_pos="decision", kv_pos="all", metric: dict | None = None, top: int = 15,
                      layers: list | None = None):
        """Rank senders one at a time by their path-patching recovery to the given receivers (see path_patch for
        what the number means and its caveats, incl. MLP receivers). senders: 'heads_before' (every head in layers before the earliest
        receiver layer; all layers for receivers='logits'), 'mlps_before', 'components_before' (both), or an
        explicit list [[l, h] | ["mlp", l], ...]. layers=[l0, l1] restricts a named set to l0 <= layer < l1. receivers may
        include MLPs, e.g. [["mlp", 19], ["mlp", 20]] (named head senders then reach up to the MLP's own layer).
        Returns the top senders by |recovery| and saves a [layers, heads+1] array (column H = MLP; unswept = nan).
        Cost: senders/6 truncated forwards plus ~1 metric forward pair per sender (measured ~1.7 s/sender on the
        1.7B model on mps, so 112 senders take ~3 min): restrict layers on a shared server."""
        from .engine import LabError

        cd, cs, m, R, m_dst, m_src = self._pp_setup(src, dst, receivers, metric)
        if abs(m_src - m_dst) < 1e-6:
            raise LabError("src and dst have the same metric value: nothing to recover")
        if isinstance(senders, str):
            if senders not in ("heads_before", "mlps_before", "components_before"):
                raise LabError("senders: 'heads_before' | 'mlps_before' | 'components_before' | explicit list")
            lo, hi = (int(layers[0]), int(layers[1])) if layers else (0, self.L)
            lh, lm = (min(hi, self._pp_lim(R, x)) for x in ("head", "mlp"))
            S = ([("head", l, h) for l, h in self._head_units(range(lo, lh))] if senders != "mlps_before" else []) + \
                ([("mlp", l, None) for l in range(lo, lm)] if senders != "heads_before" else [])
            if not S:
                raise LabError(f"no senders before layer {self._pp_lim(R, 'head')}")
        else:
            if layers:
                raise LabError("layers=[lo,hi] only applies to a named sender set, not an explicit list")
            S = self._pp_senders(senders)
        self._pp_check(S, R, m)
        vals = self._pp_run(cs, cd, m, src, [[s] for s in S], R, sender_pos, receiver_pos, kv_pos)
        den = m_src - m_dst
        rec = (np.array(vals) - m_dst) / den
        arr = np.full((self.L, self.H + 1), np.nan)
        for s, r in zip(S, rec):
            arr[s[1], s[2] if s[0] == "head" else self.H] = r
        o = np.argsort(-np.abs(rec))[:top]
        return {"m_dst": m_dst, "m_src": m_src, "receivers": [self._pp_rec(r) for r in R], "n_senders": len(S),
                "top": [self._pp_name(S[i]) + [self._rd(rec[i])] for i in o],
                "top_effect": [self._rd(vals[i] - m_dst) for i in o],
                "sum_recovery": self._rd(rec.sum()), "array": self._save(arr, f"path_{src}_to_{dst}"),
                "note": "each sender alone; recoveries are not additive in general (frozen intermediates)"}
