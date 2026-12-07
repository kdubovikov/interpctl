"""Per-source-token decomposition of a head's output (feature 2)."""

from __future__ import annotations

import torch


class SourceOps:
    """Mixin for Engine (see engine.py for helpers: _pos, _forward, _with_ivs, _cached, _eval_metric, ...)."""

    def _head_qkv(self, layer: int, head: int, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        """Recompute (fp32, cpu) q [T, hd] of `head` and k, v [T, hd] of its KV head from the attention input x [T, d]
        (post input_layernorm): projection (+ bias), q_norm / k_norm per head where the model has them (Qwen3), RoPE.
        Mirrors the HF attention forward (Qwen3 / Llama / Gemma-2) for one head."""
        from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

        from . import headmath as hm

        att = self.layers[layer].self_attn
        kvh = head // (self.H // self.hf.config.num_key_value_heads)
        hd = self.hd

        def sl(W, i):
            return W.float().cpu()[i * hd:(i + 1) * hd]

        def proj(lin, i):
            y = x @ sl(lin.weight, i).T
            b = hm.bias(lin, slice(i * hd, (i + 1) * hd))
            return y if b is None else y + b

        def rms(t, nm):
            if nm is None:
                return t
            t = t * torch.rsqrt((t ** 2).mean(-1, keepdim=True) + hm.norm_eps(nm))
            return t * hm.norm_weight(nm)
        x = x.float().cpu()
        q = rms(proj(att.q_proj, head), getattr(att, "q_norm", None))
        k = rms(proj(att.k_proj, kvh), getattr(att, "k_norm", None))
        v = proj(att.v_proj, kvh)
        q, k = apply_rotary_pos_emb(q[None, None], k[None, None], cos.float().cpu(), sin.float().cpu())
        return q[0, 0], k[0, 0], v

    def op_head_sources(self, ctx: str, layer: int, head: int, query="decision", metric: dict | None = None,
                        dir: str | None = None, by: str = "token", top: int = 15):
        """Which source tokens does head (layer, head) carry its output from, at the query position(s)? The head's
        output at query q is sum_s A[q,s] * (v_s @ W_O,h) (v_s from the head's KV head under GQA). Per source s this
        reports: weight = A[q,s]; norm = ||A[q,s] * v_s W_O,h|| (size of the contribution vector in the residual);
        ov_norm = the same per unit weight (what the head WOULD write if it attended fully to s); dla = the
        contribution's direct logit attribution onto the metric; dla_frac = dla / total head dla (can exceed 1 or be
        negative when sources cancel). Large dla with small weight means a high-gain token (see ov_norm), not high
        attention. dla matches op_dla's convention: readout metric -> (W_U[a]-W_U[b]) through the final norm frozen at
        the query's final residual (first token of a/b only; the query 'decision' is the last token of ctx+suffix,
        the readout position); probe metric -> projection on the unit probe direction (zero for layers above the
        probe layer); dir=<name> overrides the metric: projection of the contribution onto that unit direction
        (no final norm). query: 'decision' or any position spec; several queries are averaged (weights, vectors,
        dla; each with its own frozen final norm). by='token' returns the top-N sources by |dla| plus the 5 most
        attended, and always a per-span table; by='span' returns only the span table. Spans are partitioned: each
        token goes to the smallest span containing it ('suffix' for readout suffix tokens, 'other' otherwise).
        totals.z_rel_err / contrib_rel_err compare the recomputed head output with the model's actual o_proj input
        (~1e-6 fp32, ~1e-2 bf16); totals.dla_actual is the head's dla computed from the captured output.
        Cost: one forward pass plus a few matmuls (<1 s); no attention-implementation switch.
        Recurrent layers (delta rule / DPLR / Mamba2 SSD) delegate to state_attn (exact implicit attention, `kind: "implicit"`); fla
        transformer layers and a hybrid's softmax layers read p and v from the kvmask capture (same output as above). Qwen3.5's
        output gate (z = o * sigmoid(gate_t)) is folded into every source's value at the query (one query position only).
        HF softmax layers (Qwen3, Llama, Gemma-2): A is recomputed from the layer's own pieces (q/k norms where present,
        biases, the layer's score scale, Gemma-2's attention logit softcap, and the mask the model used, so keys outside a
        sliding window get weight 0) and checked by z_rel_err against the model's actual head output.
        Gemma-2 (sandwich norms): the layer's summed o_proj output passes through post_attention_layernorm (one RMS over
        all heads) before the residual add, so a source's or head's effect on the residual is not a fixed linear function
        of its own output: `norm` / `ov_norm` and contrib_rel_err are in o_proj-output space (before that norm; exact) and
        dla, dla_frac and dla_actual are None (op_dla refuses there for the same reason); tokens are ranked by norm."""
        from .engine import LabError

        if isinstance(layer, int) and 0 <= layer < self.L and self.arch.kind[layer] in ("delta", "dplr", "ssd"):
            return self.op_state_attn(ctx, layer, head, query=query, metric=metric, dir=dir, by=by, top=top)
        fla = isinstance(layer, int) and 0 <= layer < self.L and self._kvsoft(layer)
        if not fla:
            self._need("hf_attention", "head_sources")
            self._need("head_math", "head_sources")

        c = self._get_ctx(ctx)
        layer, head, top = int(layer), int(head), int(top)
        if by not in ("token", "span"):
            raise LabError("by must be 'token' or 'span'")
        if not (0 <= layer < self.L and 0 <= head < self._nh(layer)):
            raise LabError(f"layer in [0,{self.L}), head in [0,{self._nh(layer) if 0 <= layer < self.L else self.H})")
        lt = getattr(self.hf.config, "layer_types", None)
        if lt and lt[layer] not in ("full_attention", "sliding_attention") and not fla:
            raise LabError(f"layer {layer} uses {lt[layer]}; only (sliding-window) causal softmax attention is supported")
        n_ctx, notes = len(c["ids"]), []
        u_dir, readout = None, None
        if dir is not None:
            u_dir = self._dir(dir).float().cpu()
            u_dir = u_dir / u_dir.norm()
            base, readout = list(c["ids"]), f"dir:{dir if isinstance(dir, str) else 'vector'}"
        else:
            m = self._metric(c, metric)
            if "probe" in m:
                u_dir = self._dir(m["probe"]).float().cpu()
                u_dir = u_dir / u_dir.norm()
                base, readout = list(c["ids"]), f"probe:{m['probe']}@L{int(m['layer'])}"
                if layer > int(m["layer"]):
                    notes.append(f"layer {layer} is above the probe layer {m['layer']}: its direct contribution to the probe is 0")
                    u_dir = u_dir * 0
            else:
                base = list(c["ids"]) + self._enc(m.get("suffix", ""))
                ta, tb = self._enc(m["a"]), self._enc(m["b"])
                if len(ta) > 1 or len(tb) > 1:
                    notes.append("multi-token a/b: dla uses the first token of each")
                readout = f"logit({m['a']!r}) - logit({m['b']!r})"
        T = len(base)
        qpos = [T - 1] if query in (None, "decision") else self._pos(c, query)

        kvh = head // (self._nh(layer) // self.arch.kv[layer])
        if fla:  # probabilities and values of the explicit-softmax attention (kvmask capture, GQA values expanded per KV head)
            gated = self._q_gated(layer)
            if gated and len(qpos) != 1:
                raise LabError("head_sources on a gated softmax layer (Qwen3.5) reads one query position (the gate is the query's)")
            cap = {"head": [layer], "resid": [self.L - 1], "k:p": [layer], "k:v": [layer], **({"k:x": [layer]} if gated else {})}
            _, got = self._forward([base], [[]], capture=cap, lp_pos=[[]])
            A, v = got["k:p"][layer][0, head][qpos], got["k:v"][layer][0][:, kvh]
            hd = self._hd(layer)
            if gated:  # q_proj rows per head: [q_h | gate_h]; z_h = o_h * sigmoid(gate_h(x_t))
                Wg = self._mix(layer).q_proj.weight.float().cpu()[head * 2 * hd + hd:(head + 1) * 2 * hd]
                v = v * torch.sigmoid(got["k:x"][layer][0, qpos[0]].float() @ Wg.T)[None]
            Wo = self._oproj(layer).weight.float().cpu()[:, head * hd:(head + 1) * hd]
        else:
            from . import headmath as hm

            cap = {}

            def pre(args, kwargs):
                x = kwargs.get("hidden_states", args[0] if args else None)
                cap["x"] = x[0].detach().float().cpu()
                cap["pe"] = kwargs["position_embeddings"]
                cap["mask"] = kwargs.get("attention_mask")
            with self._ambient_prog(lambda prog: prog.on_inputs(self.layers[layer].self_attn, pre)):
                _, got = self._forward([base], [[]], capture={"head": [layer], "resid": [self.L - 1]}, lp_pos=[[]])
            cos, sin = cap["pe"]
            sp = hm.layer(self, layer)
            q, k, v = self._head_qkv(layer, head, cap["x"], cos, sin)
            Wo = self.layers[layer].self_attn.o_proj.weight.float().cpu()[:, head * self.hd:(head + 1) * self.hd]  # [d, hd]
            sc = hm.softcap((q[qpos] @ k.T) * sp.scale, sp.softcap)  # [nq, T]
            try:
                vis = hm.allowed(cap["mask"], T)[qpos]
            except ValueError as x:
                raise LabError(f"head_sources: {x}") from None
            sc = sc.masked_fill(~vis, float("-inf"))
            A = torch.softmax(sc, -1)
        sandwich = self._sandwich_norms()
        if sandwich:
            notes.append("sandwich norms (Gemma-2): post_attention_layernorm normalises the summed o_proj output of all heads "
                         "before the residual add, so per-source dla is undefined (None); norm / ov_norm are o_proj-output space")
        VO = v @ Wo.T  # [T, d]: what a unit of attention to s writes
        nq = len(qpos)
        if sandwich:
            U = torch.zeros(nq, self.d)  # placeholder: every dla below is reported as None
        elif u_dir is not None:
            U = u_dir[None].expand(nq, -1)
        else:
            U = torch.stack([(self.W_U[ta[0]] - self.W_U[tb[0]]).float().cpu() * self._final_scale(got["resid"][self.L - 1][0, p])
                             for p in qpos])  # [nq, d]
        a_bar = A.mean(0)  # [T]
        contrib = a_bar[:, None] * VO  # [T, d] mean over queries of A[q,s] * VO[s]
        dla_s = ((A * (VO @ U.T).T).mean(0))  # [T]
        total = float(dla_s.sum())
        norm_s, ov_norm = contrib.norm(dim=-1), VO.norm(dim=-1)

        z_act = got["head"][layer][0, qpos, head]  # [nq, hd]
        o_act = z_act @ Wo.T  # [nq, d]
        o_hat = contrib.sum(0)
        z_hat = A @ v
        dla_act = float((o_act * U).sum(-1).mean())
        tot_n = float(o_act.mean(0).norm())
        totals = {"weight_sum": float(A.sum(-1).mean()), "norm": float(o_hat.norm()), "dla": total, "dla_actual": dla_act,
                  "z_rel_err": float((z_hat - z_act).norm() / (z_act.norm() + 1e-12)),
                  "contrib_rel_err": float((o_hat - o_act.mean(0)).norm() / (tot_n + 1e-12))}

        if sandwich:
            totals.update(dla=None, dla_actual=None)

        def frac(x):
            return float(x / total) if abs(total) > 1e-9 and not sandwich else None

        def dv(x):
            return None if sandwich else x

        spans = c["spans"]

        def label(s):
            if s >= n_ctx:
                return "suffix"
            ins = sorted((e - b, n) for n, (b, e) in spans.items() if b <= s < e)
            return ins[0][1] if ins else "other"
        labels = [label(s) for s in range(T)]
        rows = {}
        for s in range(T):
            if s > max(qpos):
                continue
            r = rows.setdefault(labels[s], {"span": labels[s], "n_tokens": 0, "weight": 0.0, "vec": torch.zeros_like(o_hat), "dla": 0.0})
            r["n_tokens"] += 1
            r["weight"] += float(a_bar[s])
            r["vec"] = r["vec"] + contrib[s]
            r["dla"] += float(dla_s[s])
        span_rows = sorted(({"span": r["span"], "n_tokens": r["n_tokens"], "weight": r["weight"], "norm": float(r["vec"].norm()),
                             "dla": dv(r["dla"]), "dla_frac": frac(r["dla"]),
                             "dla_per_weight": dv(r["dla"] / r["weight"] if r["weight"] > 1e-9 else None)}
                            for r in rows.values()), key=(lambda r: -r["norm"]) if sandwich else (lambda r: -abs(r["dla"])))
        out = {"ctx": ctx, "layer": layer, "head": head, "kv_head": kvh,
               "readout": readout, "query": [[p, self.tok.decode([base[p]])] for p in qpos[:8]], "totals": totals, "spans": span_rows}
        if notes:
            out["notes"] = notes
        if by == "token":
            def row(s):
                return {"pos": s, "token": self.tok.decode([base[s]]), "span": labels[s], "weight": float(a_bar[s]),
                        "norm": float(norm_s[s]), "ov_norm": float(ov_norm[s]), "dla": dv(float(dla_s[s])), "dla_frac": frac(dla_s[s])}
            valid = torch.arange(T) <= max(qpos)
            by_dla = torch.where(valid, norm_s if sandwich else dla_s.abs(), torch.tensor(-1.0)).topk(min(top, int(valid.sum()))).indices
            by_w = torch.where(valid, a_bar, torch.tensor(-1.0)).topk(min(5, int(valid.sum()))).indices
            out["tokens"] = [row(int(s)) for s in by_dla]
            out["top_attended"] = [row(int(s)) for s in by_w]
        return out
