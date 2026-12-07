"""Weight-only Q/K/V composition scores between heads (feature 4)."""

from __future__ import annotations

import numpy as np
import torch


KINDS = ("q", "k", "v")


def LabError(msg):  # engine.LabError, imported lazily (engine imports this module)
    from .engine import LabError as E

    return E(msg)


def _tr(A, B):
    """tr(A B) for symmetric-or-not batched [.., n, n] matrices, without forming A @ B."""
    return (A * B.transpose(-1, -2)).sum((-1, -2))


def head_factors(Wq, Wk, Wv, Wo):
    """Per query head, factors with the receiver-side Gram matrices. Wq/Wk/Wv: [H, hd, d] (input norm and q/k_norm
    weights already folded; k/v expanded from their KV head), Wo: [H, d, hd]. Everything stays hd-sized or hd x d."""
    Gq, Gk = Wq @ Wq.transpose(-1, -2), Wk @ Wk.transpose(-1, -2)
    Sv, Go = Wv @ Wv.transpose(-1, -2), Wo.transpose(-1, -2) @ Wo
    return {"Wq": Wq, "Wk": Wk, "Wv": Wv, "Wo": Wo, "Gq": Gq, "Gk": Gk, "Sv": Sv, "Go": Go,
            "n_qk": _tr(Gq, Gk), "n_ov": _tr(Go, Sv)}


def receiver_side(f, kind):
    """(B [H,hd,d], G [H,hd,hd], ||W_B||_F^2 [H]): score(A->B)^2 = tr(P Sv_A P^T G) / (||W_B||^2 ||OV_A||^2) with
    P = B Wo_A. q: W_QK^T-side contraction (G = Gk), k: (G = Gq), v: OV_B (G = Go_B)."""
    if kind == "q":
        return f["Wq"], f["Gk"], f["n_qk"]
    if kind == "k":
        return f["Wk"], f["Gq"], f["n_qk"]
    return f["Wv"], f["Go"], f["n_ov"]


def pair_scores(B, G, nB, Wo, Sv, nA):
    """Composition scores [Hb, Ha] = ||W_B W_OV,A||_F / (||W_B||_F ||W_OV,A||_F) with W_OV,A = Wo_A Wv_A (d x d),
    computed from hd x hd quantities only: ||W_B Wo_A Wv_A||_F^2 = tr(P Sv_A P^T G_B), P = B Wo_A (hd x hd)."""
    P = torch.einsum("bid,adj->biaj", B, Wo)
    X = torch.einsum("biaj,ajk->biak", P, Sv)
    Z = torch.einsum("bji,biak->bjak", G, X)
    num = (Z * P).sum((1, 3)).clamp_min(0)
    return torch.sqrt(num / (nB[:, None] * nA[None, :]))


def _heads(spec, L, H, name):
    if spec == "all":
        return [(l, h) for l in range(L) for h in range(H)]
    if isinstance(spec, int):
        if not 0 <= spec < L:
            raise LabError(f"{name} layer {spec} out of range 0..{L - 1}")
        return [(spec, h) for h in range(H)]
    if isinstance(spec, (list, tuple)) and len(spec) == 2 and all(isinstance(x, int) for x in spec):
        spec = [spec]
    if isinstance(spec, (list, tuple)) and spec and all(isinstance(x, (list, tuple)) and len(x) == 2 for x in spec):
        out = []
        for l, h in spec:
            if not (0 <= l < L and 0 <= h < H):
                raise LabError(f"{name} head {[l, h]} out of range (layers 0..{L - 1}, heads 0..{H - 1})")
            out.append((int(l), int(h)))
        return out
    raise LabError(f"bad {name} spec {spec!r}: use 'all', a layer int, [l, h] or [[l, h], ..]")


class CompositionOps:
    """Mixin for Engine (see engine.py for helpers: _pos, _forward, _with_ivs, _cached, _eval_metric, ...)."""

    def _comp_layer(self, l: int, fold: bool):
        """Per-head factors of layer l (cpu fp32), with the norm weights folded in: input_layernorm (and q_norm / k_norm,
        Qwen3) on the receiver side, post_attention_layernorm (Gemma-2 sandwich norm) on the sender's W_O. Norm weights are
        the effective ones (Gemma: 1 + w)."""
        from . import headmath as hm

        sp = hm.layer(self, l)
        a, lay = sp.att, sp.lay
        H, hd, d = self.H, self.hd, self.d
        KV = self.hf.config.num_key_value_heads
        rep = H // KV
        f32 = lambda w: w.detach().float().cpu()
        ln = hm.norm_weight(lay.input_layernorm) if fold else torch.ones(d)
        qn = hm.norm_weight(a.q_norm) if fold and sp.q_norm is not None else torch.ones(hd)
        kn = hm.norm_weight(a.k_norm) if fold and sp.k_norm is not None else torch.ones(hd)
        Wq = f32(a.q_proj.weight).view(H, hd, d) * ln * qn[None, :, None]
        Wk = (f32(a.k_proj.weight).view(KV, hd, d) * ln * kn[None, :, None]).repeat_interleave(rep, 0)
        Wv = (f32(a.v_proj.weight).view(KV, hd, d) * ln).repeat_interleave(rep, 0)
        Wo = f32(a.o_proj.weight)
        if fold and sp.post_attn is not None:
            Wo = hm.norm_weight(sp.post_attn)[:, None] * Wo
        Wo = Wo.view(d, H, hd).permute(1, 0, 2).contiguous()
        return head_factors(Wq, Wk, Wv, Wo)

    def _comp_null(self, kinds, n: int, seed: int = 0):
        """Scores of n random (Gaussian) sender/receiver weight sets with this model's shapes: {kind: (mean, std)}."""
        g = torch.Generator().manual_seed(seed)
        hd, d = self.hd, self.d
        r = lambda *s: torch.randn(*s, generator=g) / d ** 0.5
        S = {k: [] for k in kinds}
        for _ in range(n):
            fa = head_factors(r(1, hd, d), r(1, hd, d), r(1, hd, d), r(1, d, hd))
            fb = head_factors(r(1, hd, d), r(1, hd, d), r(1, hd, d), r(1, d, hd))
            for k in kinds:
                B, G, nB = receiver_side(fb, k)
                S[k].append(float(pair_scores(B, G, nB, fa["Wo"], fa["Sv"], fa["n_ov"])[0, 0]))
        return {k: (float(np.mean(v)), float(np.std(v)) or 1e-12) for k, v in S.items()}

    def op_composition(self, sender="all", receiver="all", kind: str = "all", top: int = 20, baseline: bool = True,
                       fold_norm: bool = True):
        """Weight-only composition scores (Elhage et al. 2021) from an earlier head A's OV circuit into a later head B:
        s = ||W_B W_OV,A||_F / (||W_B||_F ||W_OV,A||_F) in [0, 1], W_OV,A = Wo_A Wv_A (d x d). kind q: W_B = B's
        query map (A's output is read as B's query); k: B's key map; v: B's OV circuit Wo_B Wv_B. For q and k the
        score is the Frobenius norm of the composed matrix, i.e. over all directions in the 'other' operand, not
        tied to a particular token pair. sender / receiver: 'all', a layer int, [l, h] or [[l, h], ..];
        only pairs with sender layer < receiver layer exist (a head cannot read the same or a later layer's attention
        output); other pairs are dropped (error when none is left, or for one explicit [l, h] pair that is not ordered).
        Cost: factored through hd x hd matrices (no d x d matrix is ever formed); all 96768 pairs x 3 kinds on Qwen3-1.7B
        takes ~50 s (cpu fp32, blocks the server); one receiver head ~4 s.
        baseline=True adds z_random (z-score against 64 random Gaussian weight sets of the same shapes) and z_pairs
        (z-score against all valid pairs of the same kind in this call; only if >= 30 pairs). Raw scores are not
        comparable across kinds (different matrix shapes / spectra), z-scores are, roughly. z_random is typically
        huge (hundreds) because the random null is extremely tight at d=2048 and trained weights are far from
        isotropic: read it only as 'above chance'; rank and judge by z_pairs (a few sigma is a strong outlier). With kind='all', merged_top ranks by z_pairs.
        Caveats: this is a static weight statistic, not an effect on the output. It ignores the RMSNorm scale
        (input norms of A and B, the per-head q_norm/k_norm normalisation of Qwen3, and Gemma-2's post-attention norm of
        A's output; fold_norm=True folds their elementwise weights into W_Q/W_K/W_V and A's W_O (Gemma: the effective
        weight 1 + w), fold_norm=False omits them: the scores are scale-invariant, so only the per-position RMS scalars
        are dropped), projection biases, RoPE (position-dependent), the score scale and Gemma-2's logit softcap (both
        irrelevant to a normalised Frobenius score; the softcap acts on the realised logit, not on the weights), and
        everything between A and B (other heads, MLPs). Families: Qwen3, Llama (no q/k norms), Gemma-2. GQA: B's K and V projections come from its KV head (shared by the group), but k scores
        still depend on B's own query map and v scores on B's o_proj slice, so query heads of one group get different
        scores (do not deduplicate them). z values are only comparable within one call (z_pairs uses that call's pair
        set). Array rows/cols follow the order of the receiver/sender spec ('all' or a layer: l*H+h). Confirm with head_sweep / run ivs before claiming a pathway.
        Returns per kind: top [[sender_l, sender_h, receiver_l, receiver_h, score, z_random, z_pairs]] and the full
        [n_receivers, n_senders] array (nan for invalid pairs) saved to disk."""
        self._need("hf_attention", "composition")
        self._need("head_math", "composition")
        kinds = KINDS if kind == "all" else (kind,)
        if any(k not in KINDS for k in kinds):
            raise LabError("kind must be 'q', 'k', 'v' or 'all'")
        S, R = _heads(sender, self.L, self.H, "sender"), _heads(receiver, self.L, self.H, "receiver")
        if len(S) == 1 and len(R) == 1 and S[0][0] >= R[0][0]:
            raise LabError(f"sender layer {S[0][0]} must be < receiver layer {R[0][0]} (a head reads only earlier layers' "
                           f"attention output)")
        if not any(s[0] < r[0] for s in S for r in R):
            raise LabError("no valid (sender, receiver) pair: sender layer must be < receiver layer")
        Sl, Rl = sorted({s[0] for s in S}), sorted({r[0] for r in R})
        sidx = {s: i for i, s in enumerate(S)}
        ridx = {r: i for i, r in enumerate(R)}
        res = {k: np.full((len(R), len(S)), np.nan) for k in kinds}
        facs = {}
        fac = lambda l: facs.setdefault(l, self._comp_layer(l, fold_norm))
        for lb in Rl:
            rh = [h for (l, h) in R if l == lb]
            ri = torch.tensor(rh)
            for la in (x for x in Sl if x < lb):
                sh = [h for (l, h) in S if l == la]
                si = torch.tensor(sh)
                fa, fb = fac(la), fac(lb)
                for k in kinds:
                    B, G, nB = receiver_side(fb, k)
                    sc = pair_scores(B[ri], G[ri], nB[ri], fa["Wo"][si], fa["Sv"][si], fa["n_ov"][si]).numpy()
                    for i, h in enumerate(rh):
                        for j, g in enumerate(sh):
                            res[k][ridx[(lb, h)], sidx[(la, g)]] = sc[i, j]
        null = self._comp_null(kinds, 64) if baseline else {}
        out, merged = {}, []
        for k in kinds:
            A = res[k]
            valid = np.argwhere(~np.isnan(A))
            vals = A[~np.isnan(A)]
            zp_ok = baseline and len(vals) >= 30
            mu, sd = (float(vals.mean()), float(vals.std()) or 1e-12) if zp_ok else (None, None)
            rows = []
            for i, j in valid[np.argsort(-vals)[:top]]:
                row = [*S[j], *R[i], float(A[i, j])]
                if baseline:
                    row += [float((A[i, j] - null[k][0]) / null[k][1]), float((A[i, j] - mu) / sd) if zp_ok else None]
                rows.append(row)
            if zp_ok:
                merged += [[k, *r] for r in rows]
            out[k] = {"n_pairs": int(len(vals)), "top": rows, "array": self._save(A, f"composition_{k}"),
                      "score_mean": float(vals.mean()), "score_std": float(vals.std()),
                      **({"random_null": {"mean": null[k][0], "std": null[k][1]}} if baseline else {})}
        res_out = {"columns": ["sender_layer", "sender_head", "receiver_layer", "receiver_head", "score", "z_random", "z_pairs"]
                   if baseline else ["sender_layer", "sender_head", "receiver_layer", "receiver_head", "score"],
                   "senders": [list(s) for s in S] if len(S) <= 64 else f"{len(S)} heads",
                   "receivers": [list(r) for r in R] if len(R) <= 64 else f"{len(R)} heads", "kinds": out,
                   "fold_norm": fold_norm}
        if kind == "all" and merged:
            res_out["merged_top"] = sorted(merged, key=lambda r: -r[-1])[:top]
        return res_out

    def op_head_qk(self, layer: int, head: int, dst: list | None = None, src: list | None = None, offset: int = 0):
        """Content-only attention logit of one head between two sets of inputs, computed from weights: for each
        dst item (query side) and src item (key side), the head's pre-softmax logit scale * q . k with
        q = q_norm(Wq . norm(x_dst) + b_q), k = k_norm(Wk . norm(x_src) + b_k), norm = the layer's input_layernorm
        (all exact, nothing folded away; q_norm / k_norm only where the model has them (Qwen3), biases only where it has
        them), scale = the layer's own `scaling` (head_dim**-0.5; Gemma-2 query_pre_attn_scalar**-0.5), RoPE from the
        model's rotary module (its rope scaling included) applied for dst at position `offset` and src at position 0
        (offset = dst position - src position; 0 = no rotation). With the items as the only tokens of a sequence (src at
        0, dst at offset) at layer 0 this is exactly the model's own logit. Items: a token string (its input embedding as
        the model computes it, Gemma's sqrt(d) scaling included, so only meaningful for early layers where the residual is
        still close to the embedding) or 'dir:<name>' (a registered direction used as a residual vector; a direction's
        norm is irrelevant). Returns matrix [len(dst), len(src)] `logits`: the logits BEFORE any attention softcap
        (relative: only differences along a row, i.e. across keys for one query, matter) and, per dst, the top src.
        Gemma-2 (attention logit softcap c): also `logits_softcapped` = c * tanh(logits / c), what the softmax sees, and
        `softcap` = c. Sliding-window layers (Gemma-2 local layers): an offset >= the window is a key the layer masks,
        refused. Cost: trivial. Caveat: real residuals at layer > 0 are not token embeddings; a value here says what the
        weights prefer, not what the model does in context (use `attn` / `qk_attrib` for that)."""
        self._need("hf_attention", "head_qk")
        self._need("head_math", "head_qk")
        if not 0 <= layer < self.L or not 0 <= head < self.H:
            raise LabError("layer/head out of range")
        if not dst or not src:
            raise LabError("pass dst and src: lists of token strings or 'dir:<name>'")
        from transformers.models.qwen3.modeling_qwen3 import rotate_half

        from . import headmath as hm

        sp = hm.layer(self, layer)
        a, lay = sp.att, sp.lay
        if sp.window and int(offset) >= sp.window:
            raise LabError(f"layer {layer} is a sliding-window layer (window {sp.window}): a key {int(offset)} positions back is "
                           f"masked, its logit is never used. Use offset < {sp.window} or a global layer")
        hd = self.hd
        kvh = head // (self.H // self.hf.config.num_key_value_heads)
        f32 = lambda w: w.detach().float().cpu()
        Wq = f32(a.q_proj.weight)[head * hd:(head + 1) * hd]
        Wk = f32(a.k_proj.weight)[kvh * hd:(kvh + 1) * hd]
        bq, bk = hm.bias(a.q_proj, slice(head * hd, (head + 1) * hd)), hm.bias(a.k_proj, slice(kvh * hd, (kvh + 1) * hd))
        ln = hm.norm_weight(lay.input_layernorm)
        eps = hm.norm_eps(lay.input_layernorm)
        emb = self.hf.model.embed_tokens

        def vec(item):
            if isinstance(item, str) and item.startswith("dir:"):
                return self._dir(item[4:]).float().cpu()
            ids = self._enc(item)
            if len(ids) != 1:
                raise LabError(f"{item!r} is {len(ids)} tokens; use single tokens (with leading space where needed)")
            if type(emb) is torch.nn.Embedding:
                return f32(emb.weight[ids[0]])
            return f32(emb(torch.tensor([ids[0]], device=emb.weight.device))[0])  # Gemma: scaled embedding

        rms = lambda x, w, e=eps: x * torch.rsqrt((x ** 2).mean(-1, keepdim=True) + e) * w
        X = lambda items: rms(torch.stack([vec(i) for i in items]), ln)
        q, k = X(dst) @ Wq.T, X(src) @ Wk.T
        if bq is not None:
            q = q + bq
        if bk is not None:
            k = k + bk
        if sp.q_norm is not None:
            q = rms(q, hm.norm_weight(sp.q_norm), hm.norm_eps(sp.q_norm))
        if sp.k_norm is not None:
            k = rms(k, hm.norm_weight(sp.k_norm), hm.norm_eps(sp.k_norm))
        if offset:
            cos, sin = self.hf.model.rotary_emb(q, torch.tensor([[int(offset)]]))
            q = q * cos[0, 0].float() + rotate_half(q) * sin[0, 0].float()
        M = (q @ k.T) * sp.scale
        top = {str(dst[i]): [[str(src[j]), round(float(M[i, j]), 3)] for j in M[i].argsort(descending=True)[:5]]
               for i in range(len(dst))}
        out = {"layer": layer, "head": head, "offset": offset, "dst": dst, "src": src, "logits": M.tolist(), "top_src_per_dst": top}
        if sp.softcap:
            out.update(softcap=sp.softcap, logits_softcapped=hm.softcap(M, sp.softcap).tolist())
        return out
