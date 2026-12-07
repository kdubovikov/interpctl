"""QK attribution: decompose a head's actual pre-softmax scores into upstream components on the query and key sides."""

from __future__ import annotations

import math

import numpy as np
import torch
from transformers.models.qwen3.modeling_qwen3 import rotate_half


def _rope(x, cos, sin):
    """RoPE for x [..., P, hd] with cos/sin [P, hd] (same convention as transformers' apply_rotary_pos_emb)."""
    return x * cos + rotate_half(x) * sin


class QKOps:
    """Mixin for Engine (see engine.py for helpers: _pos, _forward, _with_ivs, _cached, _eval_metric, ...)."""

    def op_qk_attrib(self, ctx: str, layer: int, head: int, query="decision", keys=None, contrast=None, top: int = None,
                     pairs: bool = False, verify: bool = False, detail: bool = False):
        """WHY does head (layer, head) attend where it does? DEFAULT RETURN IS COMPACT (~1 KB): query tokens, per key group the
        actual mean score and attention mass, and for contrast=[A, B] the softmax verdict (log mass ratio = weighted_delta +
        entropy_term, mean/max deltas, who each summary prefers), the position split (positional vs content, for log mass and
        mean score, plus attention mass before/after the RoPE swap), the top components on the query side and the key side as
        [name, signed value] pairs (default top=5, by |value|) with their sums by kind (emb/heads/mlps/other) and the
        reconstruction residuals. Without contrast: per group score, mass and top components (with contrast, per-group rows are detail-only) (3 per side if more than 2
        groups). Every number is the same float as in the detail=True return. detail=True returns the full tables
        (all fields below: top=15 rows with 'frac', per-group and per-target blocks, per_query, max tokens, pairs, scores of
        the position swap). The full [target, side, component] contribution array is ALWAYS saved (key 'array', names in
        <array>.names.json) whatever 'detail' is. Everything below describes the detail=True fields; compact keys keep the
        same names. Decomposes the ACTUAL pre-softmax attention score
        s(q,k) = <RoPE_q(q_norm(W_Q n(x_q))), RoPE_k(k_norm(W_K n(x_k)))> / sqrt(hd) into the upstream components that
        wrote the residual stream the head reads: 'emb' (token embedding), 'L{l}H{h}' (each earlier head's o_proj
        output), 'L{l}MLP' (each earlier MLP output) and 'other' (actual residual minus the sum of those: ~1e-6 in fp32,
        bf16 rounding otherwise). Components are the same on both sides, ordered emb, then per layer its heads 0..H-1,
        then its MLP, then other. GQA: the key is the head's KV head (reported as kv_head).
        Two exact decompositions of the same number (they are NOT additive with each other):
          query_side[c] = score contribution when component c is taken at the QUERY position and dotted with the FULL
                          key (what the query component asks for);
          key_side[c]   = the full query dotted with component c at the KEY position (what the key component offers).
        Both sum to the score. This holds because every nonlinearity is linearised at its actual value: input_layernorm
        and q_norm/k_norm are fixed per-position rescalings (x/rms * w with rms taken from the actual vector) and RoPE is
        a fixed rotation, so q and k are exactly sums of per-component vectors. Units: pre-softmax score units
        (including the 1/sqrt(hd) factor). pairs=True adds top (query component, key component) pairs: the score is
        also sum_{c,c'} q_c . k_c' / sqrt(hd), pair values sum to the score, row/column sums give query_side/key_side.
        Targets. keys = list of position specs (span name, int, list of ints, 'after:<span>', ...; each item is one key
        group; default: all spans, or the two contrast spans). query: position spec; several queries are averaged
        (at most 64); only keys at or before each query count (causal). For a group g the reported score is the mean
        over queries and over the group's keys of s(q,k); 'mass' is the actual attention weight on the group (softmax
        over all earlier keys, mean over queries) and max_tokens the key of the group each query attends to most.
        contrast=[A, B] (e.g. ['obs','self']) is the main use: softmax only sees score DIFFERENCES between keys, so a
        component that adds the same amount to every key (an offset) is irrelevant. Three targets, each exact (query_side
        and key_side each sum to its delta), and they can DISAGREE, so read 'verdict' before concluding which span wins:
          'softmax' (THE head's preference): log(mass_A / mass_B), mass = attention weight on the span, per query, mean
              over queries. Exact identity log mass_A = sum_k w_k s_k + H_A - log Z with w = softmax of s WITHIN the span
              and H_A its entropy, so log(mass_A/mass_B) = weighted_delta + entropy_term, weighted_delta = (attention-
              weighted mean score over A) - (same over B) (this part is attributed: its 'delta'; the weights are held at
              their actual values, so it is linear in s) and entropy_term = H_A - H_B (reported, not attributed: it is the
              'how many keys share the span, how evenly' term, = log(n_A/n_B) for flat scores). mass_a / mass_b are the
              mean attention masses, log_mean_mass_ratio = log(mass_a/mass_b) (a different average: the mean of per-query
              log ratios can differ in sign from the log ratio of mean masses when queries disagree or have very unequal
              masses; frac_queries_a = share of queries with more mass on A, per_query lists the first 16 queries' log
              ratios: if they disagree, rerun with query=<one token>). Positive = the head puts more mass on A.
          'mean': attribution of mean_k in A s - mean_k in B s, the UNWEIGHTED mean score of the spans. NOT the head's
              preference: softmax weighs by log-sum-exp, not by the mean, and spans have different lengths, so its sign
              can disagree with the attention mass. Use it only as a smooth, additive summary of the scores.
          'max': the same for each query's max-attention token of A minus that of B (noisy: one token each).
        A component's 'frac' is value / delta (can exceed 1 or be negative when components cancel). Per-group attributions
        are returned when no contrast is given or keys is given explicitly; with a contrast only the contrast is detailed.
        'verdict' gives the winner by each summary (softmax = mean log ratio, mean_mass = log of mean masses, mean, max) and
        whether they agree.
        Position counterfactual (contrast only, key-side RoPE swap): s(a@b) = score of A's keys with their content
        UNCHANGED (post k_norm, pre-RoPE key vectors) but rotated to the RoPE position of the paired token of B (k-th
        of A -> k-th of B; unequal lengths pair by relative rank, a single token maps to the first token of the other
        span), and s(b@a) the reverse; s(a@a), s(b@b) are the actual scores. For a per-span summary u (mean score, or
        log-sum-exp of the span's scores) and target T = u_A - u_B (T = u(a@a) - u(b@b)): positional = 1/2[(u(a@a) -
        u(a@b)) + (u(b@a) - u(b@b))] (what the positions alone contribute: swapping positions flips this term), content
        = 1/2[(u(a@a) - u(b@a)) + (u(a@b) - u(b@b))], positional + content = T. It is computed for the softmax target (u =
        log-sum-exp, 'position.log_mass': what recency does to the log mass ratio; the other keys cancel in the ratio) and for the mean-score target ('position.mean_score').
        'attn_mass' = mass on A and B before/after the swap (softmax recomputed over all earlier keys, other keys
        unchanged). Caveats: only the explicit RoPE rotation moves; the key's residual still carries implicit order
        information (what it attended to, causal position cues) and the query keeps its position, so 'content' includes
        implicit position; a key moved past the query (position > query) is a formal rotation only, counted in
        n_noncausal; unmasked RoPE scores of such keys are not realisable. Within-span token order is preserved. Keys of
        a span after a query are excluded for that query (causal); queries seeing nothing of A or B are dropped
        (n_valid_queries), all spans after the last query raise.
        verify=True also runs an eager-attention pass and reports attn_max_abs_err = max |softmax(recomputed score) -
        the model's attention weights| for this head. Always reported: recon = max |recomputed - actual| over the
        score matrix, where 'actual' uses the model's own q_norm/k_norm outputs (1e-5 fp32, ~1e-2 bf16), and per target
        residual = max |sum of side - actual|. Cost: one forward pass (no grad) plus a few GEMMs on the CPU, ~1-3 s
        for a 1.7B model at layer 17, scaling with layer index, context length and number of queries. Saves
        [targets, 2 (query/key side), components] contributions as .npy with a sidecar .names.json.
        Families (the arch flag head_math): Qwen3 as above. Llama: no q_norm/k_norm (q and k are the projections
        themselves; 'actual' in recon is the model's q_proj/k_proj output), RoPE from the model's own position embeddings
        (rope scaling included); projection biases, where a model has them, are extra components: 'bias' (q bias on the
        query side, k bias on the key side) and 'L{l}Obias' (an earlier layer's o_proj bias; by_kind 'bias').
        Gemma-2: the score is scale * q.k with the layer's own scale (query_pre_attn_scalar**-0.5) and it is the logit
        BEFORE the attention softcap: score, every component, pairs and the mean / max / weighted_delta targets are
        pre-softcap logits (the cap c*tanh(s/c) is nonlinear, so they could not be split exactly after it), while 'mass',
        attention weights, log-sum-exps, the softmax verdict and the position attn_mass use the capped logits the softmax
        sees. The softmax identity becomes log_mass_ratio = weighted_delta + softcap_term + entropy_term, softcap_term =
        (capped minus pre-cap attention-weighted mean score of A) minus the same for B; `softcap` reports c. Sandwich
        norms: an earlier head's / MLP's component is its share of the residual write AFTER post_attention_layernorm /
        post_feedforward_layernorm, with the norm's 1/rms frozen at its actual value (the attention norm divides the
        layer's summed o_proj output by one rms per position, so head shares sum exactly to the actual write but each
        depends on the other heads through that rms, as input_layernorm's rms couples the components already); the
        embedding component includes Gemma's sqrt(d) scaling. Masks: the mask is the one the model used for this layer
        (read from the attention call): keys a query cannot see (later positions; on a sliding-window layer, keys
        `window` or more positions back) are excluded exactly as 'causal' above (a single-key group outside the window
        returns score None); position-swap rotations onto a masked position count in n_noncausal."""
        self._need("hf_attention", "qk_attrib")
        self._need("head_math", "qk_attrib")
        from . import headmath as hm
        from .engine import LabError

        c = self._get_ctx(ctx)
        layer, head, top = int(layer), int(head), (int(top) if top is not None else (15 if detail else 5))
        if not (0 <= layer < self.L and 0 <= head < self.H):
            raise LabError(f"layer in [0,{self.L}), head in [0,{self.H})")
        att = self.layers[layer].self_attn
        sp = hm.layer(self, layer)
        nkv = self.hf.config.num_key_value_heads
        kvh, hd, H = head // (self.H // nkv), self.hd, self.H
        qpos = self._pos(c, query)
        if len(qpos) > 64:
            raise LabError(f"{len(qpos)} query positions; at most 64")
        ids, T = list(c["ids"]), len(c["ids"])
        Tk, nq = max(qpos) + 1, len(qpos)

        def group(spec):
            return self._pos(c, spec)
        if contrast is not None:
            if not isinstance(contrast, (list, tuple)) or len(contrast) != 2:
                raise LabError("contrast must be [A, B] (two position specs, e.g. ['obs', 'self'])")
            PA, PB = group(contrast[0]), group(contrast[1])
            if set(PA) & set(PB):
                raise LabError("contrast groups must be disjoint")
            la, lb = (str(x) if isinstance(x, str) else f"pos{x}" for x in contrast)
            if not any(p < Tk for p in PA) or not any(p < Tk for p in PB):
                raise LabError("a contrast span lies entirely after the last query position")
            if not any(min(PA) <= qi and min(PB) <= qi for qi in qpos):
                raise LabError("no query position sees both contrast spans (queries must come after the first token of each)")
        explicit = keys is not None
        if keys is None:
            glist = [str(contrast[0]), str(contrast[1])] if contrast is not None else sorted(c["spans"])
            gspecs = [contrast[0], contrast[1]] if contrast is not None else glist
        else:
            gspecs = [keys] if isinstance(keys, (str, int, dict)) else list(keys)
            glist = [x if isinstance(x, str) else f"pos{x}" for x in gspecs]
        groups = {}
        for lab, spec in zip(glist, gspecs):
            groups[lab] = [p for p in group(spec)]

        # ------------------------------------------------------------- capture the actual forward
        cap = {}

        def h_x(args, kwargs):
            cap["x"] = (kwargs.get("hidden_states", args[0] if args else None))[0].detach().float().cpu()

        def h_pe(args, kwargs):
            cap["pe"] = kwargs["position_embeddings"]
            cap["mask"] = kwargs.get("attention_mask")
        # q / k before RoPE as the model computes them: the q_norm / k_norm outputs (Qwen3), else the projections (+ bias)
        qsrc, ksrc = (att.q_norm, att.k_norm) if sp.q_norm is not None else (att.q_proj, att.k_proj)

        def add(prog):
            prog.on_inputs(self.layers[layer], h_x)
            prog.on_inputs(att, h_pe)
            prog.on_output(qsrc, lambda o: cap.__setitem__("qt", o[0].reshape(o.shape[1], -1, hd)[:, head].detach().float().cpu()))
            prog.on_output(ksrc, lambda o: cap.__setitem__("kt", o[0].reshape(o.shape[1], -1, hd)[:, kvh].detach().float().cpu()))
            if verify:
                prog.on_output(att, lambda o: cap.__setitem__("aw", o[1][0, head].detach().float().cpu()))
        prev = self.hf.config._attn_implementation
        if verify:
            self.hf.set_attn_implementation("eager")
        try:
            Ls = list(range(layer))
            with self._ambient_prog(add):
                _, got = self._forward([ids], [[]], capture={"head": Ls, "mlp": Ls}, lp_pos=[[]])
        finally:
            if verify:
                self.hf.set_attn_implementation(prev)
        x = cap["x"]  # [T, d] actual residual entering the layer (pre input_layernorm)
        cos, sin = (t[0].float().cpu() for t in cap["pe"])  # [T, hd]
        zs = {l: got["head"][l][0] for l in Ls}  # [T, H, hd]
        mlps = {l: got["mlp"][l][0] for l in Ls}  # [T, d]
        E = self.hf.model.embed_tokens
        idx = torch.tensor(ids, device=self.device)
        emb = (E.weight[idx] if type(E) is torch.nn.Embedding else E(idx)).float().cpu()  # Gemma: scaled by sqrt(d)
        ln = self.layers[layer].input_layernorm
        ln_w = hm.norm_weight(ln)
        rms_x = torch.sqrt((x ** 2).mean(-1) + hm.norm_eps(ln))  # [T]
        scale = sp.scale
        Wq = att.q_proj.weight.float().cpu()[head * hd:(head + 1) * hd]
        Wk = att.k_proj.weight.float().cpu()[kvh * hd:(kvh + 1) * hd]
        bq, bk = hm.bias(att.q_proj, slice(head * hd, (head + 1) * hd)), hm.bias(att.k_proj, slice(kvh * hd, (kvh + 1) * hd))
        qk_bias = bq is not None or bk is not None
        qpos_t, kpos_t = torch.tensor(qpos), torch.arange(Tk)
        try:
            allowed = hm.allowed(cap["mask"], T)  # [T, T] the layer's mask as the model applied it (causal, sliding window)
        except ValueError as e:
            raise LabError(f"qk_attrib: {e}") from None
        vis = allowed[qpos_t][:, :Tk]  # [nq, Tk] keys each query sees

        def seen(i, P):
            return [p for p in P if p < Tk and bool(vis[i, p])]
        # what each earlier layer writes into the residual: o_proj(z) (+ bias) and the MLP output, or (sandwich norms) their
        # post_attention_layernorm / post_feedforward_layernorm, the attention norm linearised at its actual 1/rms per position
        wr = {}
        for l in Ls:
            sl = hm.layer(self, l)
            Wo = sl.att.o_proj.weight.float().cpu()  # [d, H*hd]
            bo = hm.bias(sl.att.o_proj)
            g = inv = None
            if sl.post_attn is not None:
                o = zs[l].reshape(T, -1) @ Wo.T + (bo if bo is not None else 0)
                g, inv = hm.norm_weight(sl.post_attn), torch.rsqrt((o ** 2).mean(-1) + hm.norm_eps(sl.post_attn))  # [d], [T]
                Wo, bo = g[:, None] * Wo, (g * bo if bo is not None else None)
            wr[l] = {"Wo": Wo, "bo": bo, "inv": inv,
                     "mlp": hm.rms_norm(mlps[l], sl.post_mlp) if sl.post_mlp is not None else mlps[l]}
        o_bias = any(w["bo"] is not None for w in wr.values())

        # ------------------------------------------------------------- actual scores and attention
        q_act = _rope(cap["qt"][qpos_t], cos[qpos_t], sin[qpos_t])  # [nq, hd]
        k_act = _rope(cap["kt"][:Tk], cos[:Tk], sin[:Tk])  # [Tk, hd]
        S = scale * q_act @ k_act.T  # [nq, Tk] actual scores, unmasked (pre-softcap: the attributed quantity)
        Sc = hm.softcap(S, sp.softcap)  # what the softmax sees (the same tensor without a softcap)
        A = torch.softmax(Sc.masked_fill(~vis, float("-inf")), -1)

        # ------------------------------------------------------------- per-component pre-norm projections
        def project(W, pos, b):
            """(stream of (names, pre [n, P, hd]), total [P, hd]): W n(component) (+ b), n linearised at the actual rms."""
            Ww = W * ln_w[None]
            r = rms_x[pos][:, None]
            tot = x[pos] @ Ww.T / r
            if b is not None:
                tot = tot + b

            def stream():
                acc = emb[pos] @ Ww.T / r
                yield ["emb"], acc[None]
                for l in Ls:
                    w = wr[l]
                    M = (Ww @ w["Wo"]).view(hd, H, hd)  # head h: W_w Wo_h, [hd_out, hd_z]
                    hch = torch.einsum("ahb,phb->hpa", M, zs[l][pos]) / r
                    if w["inv"] is not None:  # sandwich norm: frozen 1/rms of the layer's o_proj output
                        hch = hch * w["inv"][pos][None, :, None]
                    acc = acc + hch.sum(0)
                    yield [f"L{l}H{h}" for h in range(H)], hch
                    if o_bias:
                        ob = (Ww @ w["bo"])[None] / r if w["bo"] is not None else torch.zeros(len(pos), hd)
                        if w["bo"] is not None and w["inv"] is not None:
                            ob = ob * w["inv"][pos][:, None]
                        acc = acc + ob
                        yield [f"L{l}Obias"], ob[None]
                    m = w["mlp"][pos] @ Ww.T / r
                    acc = acc + m
                    yield [f"L{l}MLP"], m[None]
                if qk_bias:
                    bb = (b if b is not None else torch.zeros(hd))[None].expand(len(pos), hd)
                    acc = acc + bb
                    yield ["bias"], bb[None]
                yield ["other"], (tot - acc)[None]
            return stream(), tot

        def finish(pre, tot, nm, pos):
            """q_norm / k_norm (where the model has them) at the actual rms (rescaling per position), then RoPE. pre [n, P,
            hd], tot [P, hd]."""
            if nm is None:
                return _rope(pre, cos[pos], sin[pos]), _rope(tot, cos[pos], sin[pos])
            rms = torch.sqrt((tot ** 2).mean(-1) + hm.norm_eps(nm))
            f = hm.norm_weight(nm)[None, :] / rms[:, None]
            return _rope(pre * f, cos[pos], sin[pos]), _rope(tot * f, cos[pos], sin[pos])

        st, qtot_pre = project(Wq, qpos_t, bq)
        names, chunks = [], []
        for nm_, ch in st:
            names += nm_
            chunks.append(ch)
        qc, q_tot = finish(torch.cat(chunks), qtot_pre, sp.q_norm, qpos_t)  # [nc, nq, hd], [nq, hd]
        nc = len(names)
        st, ktot_pre = project(Wk, kpos_t, bk)
        _, k_tot = finish(torch.zeros(1, Tk, hd), ktot_pre, sp.k_norm, kpos_t)  # [Tk, hd]
        S_rec = scale * q_tot @ k_tot.T
        recon = float((S_rec - S)[vis].abs().max())

        # ------------------------------------------------------------- targets: weight matrices W[t, nq, Tk]
        def uniform(P, rows):
            W = torch.zeros(nq, Tk)
            P = [p for p in P if p < Tk]
            if not P:
                return W
            W[:, P] = 1.0
            W = W * vis * rows[:, None]
            s = W.sum(-1, keepdim=True)
            return torch.where(s > 0, W / s.clamp_min(1), W)

        def argmax_w(P, rows):
            W = torch.zeros(nq, Tk)
            for i in range(nq):
                cand = seen(i, P)
                if cand and rows[i]:
                    W[i, max(cand, key=lambda p: float(A[i, p]))] = 1.0
            return W

        def softmax_w(P, rows):
            W = torch.zeros(nq, Tk)
            for i in range(nq):
                cand = seen(i, P)
                if cand and rows[i]:
                    W[i, cand] = torch.softmax(Sc[i, cand], -1)
            return W

        def has(P):
            return torch.tensor([bool(seen(i, P)) for i in range(nq)], dtype=torch.float32)

        def norm_rows(W, rows):
            nv = float(rows.sum())
            return W / nv if nv > 0 else W
        targets, tinfo = {}, {}
        for lab, P in groups.items():
            rows = has(P)
            tinfo[lab] = rows
            if explicit or contrast is None:
                targets[lab] = norm_rows(uniform(P, rows), rows)
        if contrast is not None:
            rows = has(PA) * has(PB)
            if rows.sum() == 0:
                raise LabError("no query position sees both contrast spans under this layer's mask (sliding window)")
            WA, WB = uniform(PA, rows), uniform(PB, rows)
            MA, MB = argmax_w(PA, rows), argmax_w(PB, rows)
            targets["A-B"] = norm_rows(WA - WB, rows)
            targets["A*-B*"] = norm_rows(MA - MB, rows)
            targets["_A"], targets["_B"] = norm_rows(WA, rows), norm_rows(WB, rows)
            SA, SB = softmax_w(PA, rows), softmax_w(PB, rows)  # within-span attention weights
            targets["L"] = norm_rows(SA - SB, rows)
            targets["_AW"], targets["_BW"] = norm_rows(SA, rows), norm_rows(SB, rows)
            targets["_A*"], targets["_B*"] = norm_rows(MA, rows), norm_rows(MB, rows)
        tn = list(targets)
        Wt = torch.stack([targets[k] for k in tn])  # [t, nq, Tk]
        score_t = (Wt * S[None]).sum((1, 2))  # actual (hooked) q/k

        # ------------------------------------------------------------- contributions
        Kbar_tot = torch.einsum("tij,jd->tid", Wt, k_tot)  # [t, nq, hd]
        Cq = scale * torch.einsum("cid,tid->tc", qc, Kbar_tot)  # query side [t, nc]
        Ck, kb_all, knames = [], [], []
        for nm_, ch in st:
            kc, _ = finish(ch, ktot_pre, sp.k_norm, kpos_t)  # [n, Tk, hd]
            Kb = torch.einsum("tij,njd->ntid", Wt, kc)
            Ck.append(scale * torch.einsum("id,ntid->tn", q_tot, Kb))
            if pairs:
                kb_all.append(Kb)
            knames += nm_
        Ck = torch.cat(Ck, 1)
        assert knames == names
        P2 = scale * torch.einsum("cid,etid->tce", qc, torch.cat(kb_all)) if pairs else None  # [t, nc(query), nc(key)]

        # ------------------------------------------------------------- reporting
        def tok(p):
            return self.tok.decode([ids[p]])

        def rows_of(v, total):
            o = v.abs().topk(min(top, nc)).indices
            return [{"comp": names[int(j)], "value": float(v[j]), "frac": (float(v[j] / total) if abs(total) > 1e-6 else None)}
                    for j in o]

        def kinds(v):
            isH = torch.tensor(["H" in n for n in names])
            isM = torch.tensor([n.endswith("MLP") for n in names])
            isE, isO = torch.tensor([n == "emb" for n in names]), torch.tensor([n == "other" for n in names])
            out = {"emb": float(v[isE].sum()), "heads": float(v[isH].sum()), "mlps": float(v[isM].sum()), "other": float(v[isO].sum())}
            if qk_bias or o_bias:
                out["bias"] = float(v[torch.tensor([n.endswith("bias") for n in names])].sum())
            return out

        def report(k):
            ti, total = tn.index(k), float(score_t[tn.index(k)])
            if k in tinfo and tinfo[k].sum() == 0:
                return {"score": None, "note": "no query position sees any key of this group (all keys after the queries)"}
            out = {"score": total, "sum_query_side": float(Cq[ti].sum()), "sum_key_side": float(Ck[ti].sum()),
                   "residual": float(max(abs(Cq[ti].sum() - total), abs(Ck[ti].sum() - total))),
                   "query_side": rows_of(Cq[ti], total), "key_side": rows_of(Ck[ti], total),
                   "by_kind": {"query_side": kinds(Cq[ti]), "key_side": kinds(Ck[ti])}}
            if pairs:
                Pm = P2[ti]
                o = Pm.abs().flatten().topk(min(top, Pm.numel())).indices
                out["pairs"] = [{"query_comp": names[int(j) // nc], "key_comp": names[int(j) % nc], "value": float(Pm.flatten()[j]),
                                 "frac": (float(Pm.flatten()[j] / total) if abs(total) > 1e-6 else None)} for j in o]
                out["sum_pairs"] = float(Pm.sum())
            return out

        def mtoks(P):
            res = []
            for i in range(min(nq, 8)):
                cand = seen(i, P)
                if cand:
                    p = max(cand, key=lambda p: float(A[i, p]))
                    res.append({"query": qpos[i], "pos": p, "token": tok(p), "attn": float(A[i, p]), "score": float(S[i, p]),
                                **({"score_softcapped": float(Sc[i, p])} if sp.softcap else {})})
            return res

        def ginfo(lab, P):
            P = [p for p in P if p < Tk]
            rows = tinfo[lab]
            sc = float((uniform(P, rows) * S).sum() / rows.sum()) if rows.sum() > 0 else None
            mass = float((A[:, P].sum(-1) * rows).sum() / rows.sum()) if P and rows.sum() > 0 else None
            return {"n_tokens": len(P), "n_valid_queries": int(rows.sum()), "score": sc, "mass": mass,
                    "mass_per_token": None if mass is None else mass / max(len(P), 1), "max_tokens": mtoks(P)}
        out = {"ctx": ctx, "layer": layer, "head": head, "kv_head": kvh, "n_components": nc,
               "query": [[p, tok(p)] for p in qpos[:8]],
               "groups": {lab: ginfo(lab, P) for lab, P in groups.items()}}
        out["recon"] = {"max_abs_err_scores": recon, "score_scale": float(S[vis].abs().max())}
        if sp.softcap:
            out["softcap"] = {"cap": sp.softcap, "note": "score / components / mean / max / weighted_delta: pre-softcap logits; "
                              "mass, softmax verdict, log-sum-exps: capped logits c*tanh(s/c)"}
        if sp.window:
            out["sliding_window"] = sp.window
        if sp.sandwich:
            out["sandwich_norms"] = "earlier heads / MLPs: shares of the post-norm residual write (attention norm 1/rms frozen)"
        if verify:
            Arec = torch.softmax(hm.softcap(S_rec, sp.softcap).masked_fill(~vis, float("-inf")), -1)
            out["recon"]["attn_max_abs_err"] = float((Arec - cap["aw"][qpos_t][:, :Tk]).abs().max())
        if explicit or contrast is None:
            for lab in groups:
                out["groups"][lab].update(report(lab))
        if contrast is not None:
            ia, ib = tn.index("_A"), tn.index("_B")
            con = {"a": la, "b": lb, "n_a": len(PA), "n_b": len(PB)}
            rows = has(PA) * has(PB)
            nr = float(rows.sum())
            con["n_valid_queries"] = int(nr)

            def wmean(x):
                return float((x * rows).sum() / nr)
            PAv, PBv = [p for p in PA if p < Tk], [p for p in PB if p < Tk]
            vA, vB = vis[:, PAv], vis[:, PBv]

            def lse(Sm, valid):
                v = torch.logsumexp(Sm.masked_fill(~valid, float("-inf")), -1)
                return torch.where(rows > 0, v, torch.zeros_like(v))
            # softmax target: log(mass_A / mass_B) = weighted_delta + entropy_term  (per query, then mean over queries)
            lA, lB = lse(Sc[:, PAv], vA), lse(Sc[:, PBv], vB)
            wA, wB = float(score_t[tn.index("_AW")]), float(score_t[tn.index("_BW")])
            # the entropy identity holds for the logits the softmax sees; softcap_term carries capped minus pre-cap
            wAc, wBc = ((float((Wt[tn.index("_AW")] * Sc).sum()), float((Wt[tn.index("_BW")] * Sc).sum())) if sp.softcap
                        else (wA, wB))
            hA, hB = wmean(lA) - wAc, wmean(lB) - wBc
            lmr = wmean(lA - lB)
            mA, mB = wmean(A[:, PAv].sum(-1)), wmean(A[:, PBv].sum(-1))
            pq = lA - lB
            sm = {"log_mass_ratio": lmr, "log_mean_mass_ratio": math.log(max(mA, 1e-30) / max(mB, 1e-30)), "frac_queries_a": wmean((pq > 0).float()),
                  "per_query": [{"query": qpos[i], "token": tok(qpos[i]), "log_mass_ratio": float(pq[i])} for i in range(nq) if rows[i]][:16], "weighted_delta": wA - wB, "entropy_term": hA - hB, "weighted_a": wA, "weighted_b": wB,
                  "entropy_a": hA, "entropy_b": hB, "mass_a": mA, "mass_b": mB, **report("L")}
            if sp.softcap:
                sm["softcap_term"] = (wAc - wBc) - (wA - wB)
            sm["delta"] = sm.pop("score")
            con["softmax"] = sm
            con["mean"] = {"mean_a": float(score_t[ia]), "mean_b": float(score_t[ib]), **report("A-B")}
            con["mean"]["delta"] = con["mean"].pop("score")
            con["max"] = {"max_a": float(score_t[tn.index('_A*')]), "max_b": float(score_t[tn.index('_B*')]), **report("A*-B*")}
            con["max"]["delta"] = con["max"].pop("score")
            con["max_tokens_a"], con["max_tokens_b"] = mtoks(PA), mtoks(PB)
            win = {"softmax": lmr, "mean_mass": sm["log_mean_mass_ratio"], "mean": con["mean"]["delta"], "max": con["max"]["delta"]}
            con["verdict"] = {"prefers": {k: (la if v > 0 else lb) for k, v in win.items()}}
            con["verdict"]["agree"] = len(set(con["verdict"]["prefers"].values())) == 1
            con["verdict"]["note"] = "'softmax' (mean per-query log mass ratio) and 'mean_mass' (log of the mean masses) are the head's attention preference; 'mean' and 'max' are other summaries of the scores"
            # position counterfactual: content of one span at the RoPE positions of the other

            def moved(Pf, Pt):
                lf, lt = len(Pf), len(Pt)
                mp = torch.tensor([Pt[int(round(k * (lt - 1) / max(lf - 1, 1)))] for k in range(lf)])
                kk = _rope(cap["kt"][Pf], cos[mp], sin[mp])
                return scale * q_act @ kk.T, mp  # [nq, lf]
            Sab, mab = moved(PAv, PB)
            Sba, mba = moved(PBv, PA)
            WAm, WBm = norm_rows(uniform(PA, rows), rows)[:, PAv], norm_rows(uniform(PB, rows), rows)[:, PBv]
            aa, bb = (WAm * S[:, PAv]).sum(), (WBm * S[:, PBv]).sum()
            ab, ba = (WAm * Sab).sum(), (WBm * Sba).sum()
            ms = {"delta": float(aa - bb), "positional": float(0.5 * ((aa - ab) + (ba - bb))), "content": float(0.5 * ((aa - ba) + (ab - bb))),
                  "scores": {"a@a": float(aa), "a@b": float(ab), "b@a": float(ba), "b@b": float(bb)}}
            Sabc, Sbac = hm.softcap(Sab, sp.softcap), hm.softcap(Sba, sp.softcap)
            laa, lab_, lba, lbb = wmean(lA), wmean(lse(Sabc, vA)), wmean(lse(Sbac, vB)), wmean(lB)
            lm = {"delta": laa - lbb, "positional": 0.5 * ((laa - lab_) + (lba - lbb)), "content": 0.5 * ((laa - lba) + (lab_ - lbb)),
                  "lse": {"a@a": laa, "a@b": lab_, "b@a": lba, "b@b": lbb}}
            mcf = [[], []]
            for i in range(nq):
                if not rows[i]:
                    continue
                s = Sc[i, : qpos[i] + 1].masked_fill(~vis[i, : qpos[i] + 1], float("-inf"))
                for Pf, Sm, in ((PAv, Sabc), (PBv, Sbac)):
                    for k, p in enumerate(Pf):
                        if vis[i, p]:
                            s[p] = Sm[i, k]
                w = torch.softmax(s, -1)
                mcf[0].append(float(w[seen(i, PAv)].sum()))
                mcf[1].append(float(w[seen(i, PBv)].sum()))
            noncausal = int(sum(1 for i in range(nq) for k, p in enumerate(mab.tolist()) if vis[i, PAv[k]] and not allowed[qpos[i], p])
                            + sum(1 for i in range(nq) for k, p in enumerate(mba.tolist()) if vis[i, PBv[k]] and not allowed[qpos[i], p]))
            con["position"] = {"log_mass": lm, "mean_score": ms,
                               "attn_mass": {"a": mA, "b": mB, "a_after_swap": float(np.mean(mcf[0])), "b_after_swap": float(np.mean(mcf[1]))},
                               "n_noncausal": noncausal}
            out["contrast"] = con
        arr = np.stack([torch.stack([Cq[i], Ck[i]]).numpy() for i in range(len(tn))])
        out["array"] = self._save(arr, f"qk_{ctx}_L{layer}H{head}")
        import json
        with open(out["array"].replace(".npy", ".names.json"), "w") as f:
            json.dump({"targets": tn, "components": names}, f)
        out["array_layout"] = {"targets": tn, "axes": "[target, side(0=query,1=key), component]; names in <array>.names.json"}
        return out if detail else self._qk_compact(out, nq)

    @staticmethod
    def _qk_compact(out, nq):
        """Projection of the full qk_attrib result onto its headline numbers (same floats, nothing recomputed)."""
        def pr(rows, n=None):
            return [[r["comp"], r["value"]] for r in rows[:n]]
        res = {k: out[k] for k in ("ctx", "layer", "head", "kv_head")}
        res["query"] = out["query"][:3]
        res["n_queries"] = nq
        con = out.get("contrast")
        res["groups"] = {lab: {k: g.get(k) for k in ("n_tokens", "score", "mass")} for lab, g in out["groups"].items()}
        if con is None:  # with a contrast the per-group tables are detail-only (the contrast block is the story)
            n = 5 if len(out["groups"]) <= 2 else 3
            for lab, g in out["groups"].items():
                if "query_side" in g:
                    res["groups"][lab].update(residual=g["residual"], query_side=pr(g["query_side"], n), key_side=pr(g["key_side"], n))
        if con is not None:
            sm, pos = con["softmax"], con["position"]
            c = {k: sm[k] for k in ("log_mass_ratio", "weighted_delta", "softcap_term", "entropy_term", "mass_a", "mass_b",
                                    "frac_queries_a") if k in sm}
            c.update(a=con["a"], b=con["b"], n_valid_queries=con["n_valid_queries"], mean_delta=con["mean"]["delta"], max_delta=con["max"]["delta"],
                     prefers=con["verdict"]["prefers"], agree=con["verdict"]["agree"])
            c["position"] = {"log_mass": {k: pos["log_mass"][k] for k in ("delta", "positional", "content")},
                             "mean_score": {k: pos["mean_score"][k] for k in ("delta", "positional", "content")},
                             "attn_mass": pos["attn_mass"]}
            if pos["n_noncausal"]:
                c["position"]["n_noncausal"] = pos["n_noncausal"]
            c["attrib_of_weighted_delta"] = {"residual": sm["residual"], "query_side": pr(sm["query_side"]), "key_side": pr(sm["key_side"]),
                                             "by_kind": sm["by_kind"]}
            if "pairs" in sm:
                c["attrib_of_weighted_delta"]["pairs"] = [[p["query_comp"], p["key_comp"], p["value"]] for p in sm["pairs"]]
            res["contrast"] = c
        res["recon"] = out["recon"]
        for k in ("softcap", "sliding_window", "sandwich_norms"):
            if k in out:
                res[k] = out[k]
        res["array"] = out["array"]
        res["note"] = "compact; detail=True: full tables; array: [target, side, comp]"
        return res
