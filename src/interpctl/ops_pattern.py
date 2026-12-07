"""Head part patching: patch only a head's attention pattern, values, queries or keys (feature 1)."""

from __future__ import annotations

import contextlib
import difflib

import torch
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, eager_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3.modeling_qwen3 import repeat_kv, rotate_half

from .noise import HALF

PARTS = ("pattern", "value", "query", "key", "output")
IMPL = "lab_pp"
# capture: {layer: None | {q, k, v, p, z}} filled during a clean src forward; edits: {layer: {...}} read during the dst forward
_PP: dict = {"capture": None, "edits": None}


def _pp_attention(module, q, k, v, mask, scaling, dropout=0.0, **kw):
    """Eager attention (GQA, additive mask) that can record a layer's q/k/v/pattern/head outputs and recompute chosen
    heads' outputs at chosen query rows with some of {pattern, value, query, key, output} swapped in from a source."""
    l, g = module.layer_idx, module.num_key_value_groups
    ks, vs = repeat_kv(k, g), repeat_kv(v, g)
    cap = kw.get("softcap")  # Gemma-2's attention logit softcap (HF passes it to the attention interface), as its eager path
    s = torch.matmul(q, ks.transpose(2, 3)) * scaling
    if cap:
        s = torch.tanh(s / cap) * cap
    if mask is not None:
        s = s + mask[:, :, :, : ks.shape[-2]]
    p = torch.softmax(s, -1, dtype=torch.float32).to(q.dtype)
    out = torch.matmul(p, vs)  # [B, H, T, hd]
    cap = _PP["capture"]
    if cap is not None and l in cap:
        cap[l] = {"q": q[0].clone(), "k": k[0].clone(), "v": v[0].clone(), "p": p[0].clone(), "z": out[0].transpose(0, 1).clone()}
    ed = (_PP["edits"] or {}).get(l)
    if ed is not None:
        sr, dpos, spos, kp = ed["src"], ed["dpos"], ed["spos"], ed["kpos"]
        Tk, Tc = k.shape[2], sr["k"].shape[1]
        mp = ed.get("dmap")  # cross-context key map (src key -> dst key, -1 unmapped); None = same positions (equal lengths)
        out = out.clone()
        for h, parts in ed["heads"]:
            kv = h // g
            if "output" in parts:
                out[:, h, dpos] = sr["z"][spos, h].to(out.dtype)
                continue
            if mp is None:
                qh = (sr["q"][h, spos][None] if "query" in parts else q[:, h, dpos])
            else:  # src query re-rotated from its own position to the dst row's position (ed["q_new"])
                qh = (ed["q_new"][h][None] if "query" in parts else q[:, h, dpos])
            kh, vh = k[:, kv], v[:, kv]
            if "key" in parts:
                kh = kh.clone()
                if mp is None:
                    kh[:, kp] = sr["k"][kv][kp].to(kh.dtype)
                else:  # mapped dst keys get the src key at the mapped position, re-rotated to the dst position
                    kh[:, ed["kd"]] = ed["k_new"][kv].to(kh.dtype)
            if "value" in parts:
                vh = vh.clone()
                if mp is None:
                    vh[:, kp] = sr["v"][kv][kp].to(vh.dtype)
                else:
                    vh[:, ed["kd"]] = sr["v"][kv][ed["ks"]].to(vh.dtype)
            sc = torch.matmul(qh.to(q.dtype), kh.transpose(1, 2)) * scaling
            if cap:
                sc = torch.tanh(sc / cap) * cap
            sc = sc + (mask[:, 0, dpos, :Tk] if mask is not None else
                       torch.where(torch.arange(Tk, device=q.device)[None] > dpos[:, None], float("-inf"), 0.0).to(sc.dtype))
            pr = torch.softmax(sc, -1, dtype=torch.float32).to(q.dtype)
            if "pattern" in parts:
                if mp is None:
                    pr = pr.clone()
                    pr[..., :Tc] = sr["p"][h, spos].to(pr.dtype)
                    pr[..., Tc:] = 0
                else:  # src pattern moved onto dst keys; mass on unmapped (or acausal) keys dropped, row renormalised
                    P = sr["p"][h, spos].to(torch.float32)
                    P = P * ((mp[None] >= 0) & (mp[None] <= dpos[:, None]))
                    P = P / P.sum(-1, keepdim=True).clamp_min(1e-30)
                    pr = torch.zeros(P.shape[0], Tk, dtype=torch.float32, device=P.device)
                    pr.scatter_add_(1, mp.clamp_min(0)[None].expand(P.shape[0], -1), P)
                    pr = pr.to(q.dtype)[None]
            out[:, h, dpos] = torch.matmul(pr, vh)
    return out.transpose(1, 2).contiguous(), None


def key_map(cs: dict, cd: dict, min_block: int = 2) -> dict:
    """Partial one-to-one map between the token positions of a source and a destination context (any lengths).
    Applied in this order, a position is linked at most once: (1) spans of the same name in both contexts: aligned by
    token index when the lengths are equal, else end-aligned (the last min(len) tokens of each; token mismatches are
    counted); (2) the tail: the longest common token suffix, and always at least the final token (decision / question
    end); (3) all still-unlinked tokens: difflib SequenceMatcher on the two token-id sequences, matching blocks of
    at least min_block identical tokens (keeps relative order; neutral turns, system prompt and task text map this way).
    Returns {'s2d': [dst index or -1 per src position], 'd2s': [...], 'stats': {...}}."""
    S, D = cs["ids"], cd["ids"]
    s2d, d2s = [-1] * len(S), [-1] * len(D)
    kinds = {"span": 0, "tail": 0, "diff": 0}
    span_align = {}

    def link(a, b, kind):
        if s2d[a] < 0 and d2s[b] < 0:
            s2d[a], d2s[b] = b, a
            kinds[kind] += 1

    for name in sorted(set(cs["spans"]) & set(cd["spans"]), key=lambda n: cd["spans"][n][0]):
        (ss, se), (ds, de) = cs["spans"][name], cd["spans"][name]
        n = min(se - ss, de - ds)
        span_align[name] = "index" if se - ss == de - ds else "end"
        for i in range(n):
            link((se - n if span_align[name] == "end" else ss) + i, (de - n if span_align[name] == "end" else ds) + i, "span")
    k = 0
    while k < min(len(S), len(D)) and S[-1 - k] == D[-1 - k]:
        k += 1
    for i in range(1, max(k, 1) + 1):
        link(len(S) - i, len(D) - i, "tail")
    us, ud = [i for i, x in enumerate(s2d) if x < 0], [j for j, x in enumerate(d2s) if x < 0]
    sm = difflib.SequenceMatcher(None, [S[i] for i in us], [D[j] for j in ud], autojunk=False)
    for b in sm.get_matching_blocks():
        if b.size >= min_block:
            for i in range(b.size):
                link(us[b.a + i], ud[b.b + i], "diff")
    pairs = [(a, b) for a, b in enumerate(s2d) if b >= 0]
    return {"s2d": s2d, "d2s": d2s, "stats": {
        "n_pairs": len(pairs), "n_src_unmapped": len(S) - len(pairs), "n_dst_unmapped": len(D) - len(pairs),
        "n_token_mismatch": sum(S[a] != D[b] for a, b in pairs), "linked_by": kinds, "span_align": span_align}}


ALL_ATTENTION_FUNCTIONS.register(IMPL, _pp_attention)
ALL_MASK_ATTENTION_FUNCTIONS.register(IMPL, eager_mask)


class PatternOps:
    """Mixin for Engine (see engine.py for helpers: _pos, _forward, _with_ivs, _cached, _eval_metric, ...)."""

    @contextlib.contextmanager
    def _pp_mode(self):
        prev = self.hf.config._attn_implementation
        self.hf.set_attn_implementation(IMPL)
        try:
            yield
        finally:
            _PP["capture"] = _PP["edits"] = None
            self.hf.set_attn_implementation(prev)

    def _rerot(self, x, delta):
        """x [..., n, hd] (post-RoPE at positions p) -> the same content rotated to positions p + delta ([n] long). RoPE
        rotations compose additively, so rotating by the position DIFFERENCE equals un-rotating at p and re-rotating at
        p + delta; entries with delta == 0 are returned bit-exactly."""
        if delta.numel() == 0:
            return x
        re = self.hf.model.rotary_emb
        cos, sin = re(x, delta[None])
        sc = getattr(re, "attention_scaling", 1.0)
        cos, sin = (cos[0] / sc).to(x.dtype), (sin[0] / sc).to(x.dtype)
        return torch.where((delta != 0)[:, None], x * cos + rotate_half(x) * sin, x)

    def op_head_part_patch(self, src: str, dst: str, heads: list, parts: list | None = None, pos="decision",
                           metric=None, together: bool = False, kpos=None, align: str = "auto",
                           max_unmapped: float = 0.25, min_block: int = 2):
        """Which PART of an attention head carries an effect: patch src -> dst for one head (or the listed heads
        jointly with together=true) at the query positions `pos` (dst indices), swapping only
          pattern - the head's attention probabilities at those query rows (dst values kept: src pattern @ dst V);
          value   - the value vectors the head reads, at every context key position, or only at `kpos` (dst pattern kept);
          query   - the head's post-norm post-RoPE query at those rows (pattern recomputed with dst keys);
          key     - the head's keys at every context key position, or only at `kpos` (pattern recomputed with dst queries);
          output  - the whole head output at those rows (equals head_sweep).
        parts: list of those names (default all five); join with '+' for a combination ('pattern+value' == output,
        'query+key' == pattern, up to fp error). Only the head's output at query rows `pos` changes; other query
        rows keep dst values (as in head_sweep), so the part patches are comparable. GQA: only the named query
        head is recomputed, the other query head sharing its KV head is untouched.
        Returns per head (or one joint row): recovery = (m_patched - m_dst)/(m_src - m_dst) for each part, delta
        (raw metric change), interaction = output - pattern - value (nonzero when the effect needs src pattern and
        src value together, e.g. 'attend to the right place' x 'read the right content'). m_dst/m_src are computed
        with this op's own eager attention so recoveries are self-consistent; m_dst_sdpa and the gap are reported
        (bf16 on 1.7B: ~0.5 logit-diff, ~2.6% of a 19-unit range; metric deltas are quantized at ~0.25, so
        recoveries below ~0.05 are noise and should not be interpreted; use fp32 or several contexts to confirm).
        Cost: ~2 s per (head, part) evaluation on 1.7B (one eager dst forward each; 3 heads x 5 parts = 32 s).
        pattern, value and output are ALWAYS evaluated per head (for the interaction term) even if not requested.
        key/value patch context positions only, so suffix/candidate tokens of an unbaked metric keep dst keys/values;
        kpos (position spec, e.g. "obs") restricts key/value patching to those dst key positions: value with kpos="obs"
        asks whether the head reads src's content at the OBS tokens themselves, vs. at later tokens that carry the OBS
        information (value with kpos=None also swaps those). Pattern is not restricted by kpos.
        patching one part leaves the others' downstream effects (later layers) to propagate normally.
        CROSS-LENGTH / CROSS-ORDER (align): align='position' (the default 'auto' when src and dst have equal length)
        pairs src position i with dst position i, exactly as before. Otherwise (default for unequal lengths, or
        align='map' to force it, REQUIRED to compare orders of equal length: there position i holds different text)
        src and dst are aligned by a key-position map (see ops_pattern.key_map): (1) spans of the same name map onto
        each other, token by token when the lengths are equal, else END-aligned (the last min(len) tokens; OBS wording
        differs between orders, so some mapped pairs have different tokens: counted as n_token_mismatch); (2) the
        question / decision tokens map by end alignment (longest common token suffix, at least the last token); (3) all
        other tokens map through an exact token-id alignment (difflib) in blocks of >= min_block identical tokens.
        Query rows `pos` without a src counterpart are dropped (rows_dropped; the returned `pos` is the rows used,
        `map.pos_src` their src positions); dst keys without a src counterpart keep dst keys/values. Per part: value = src
        V at the mapped key; key = src K at the mapped key RE-ROTATED (RoPE) from its src position to the dst position
        (so it is the content, not the src position's phase, that is swapped); query = src q re-rotated to the dst row;
        pattern = src pattern row with its mass moved onto the mapped dst keys; mass on UNMAPPED src keys (and mapped
        keys that would be acausal at the dst row) is DROPPED and the row renormalised to sum 1, so pattern recoveries
        describe the mapped part of the pattern only. Every row reports `unmapped` per head: mass_mean/mass_max = the
        src head's attention mass (over the query rows) that falls on unmapped keys, n_keys = unmapped src keys visible
        from those rows, n_keys_attended_1pct = of them, keys receiving >=1% of the mass at some row. If pattern is
        requested and any head's mass_mean > max_unmapped (default 0.25) the call is REJECTED (pass max_unmapped=1 to
        override; without pattern requested the interaction term is skipped instead). The result's `map` block gives
        the pair counts, n_src_unmapped / n_dst_unmapped, token mismatches, how pairs were linked and per-span alignment.
        A cross-order patch asks 'does the head read src content the same way at its own positions', not
        'src causes dst': positions, distances and the neighbouring tokens differ between the two contexts."""
        if heads and 0 <= int(heads[0][0]) < self.L and self.arch.kind[int(heads[0][0])] in ("delta", "dplr"):  # recurrent layers: kernel overrides (ops_state.py)
            return self._part_patch_recurrent(src, dst, heads, parts, pos, metric, together)
        self._need("hf_attention", "head_part_patch")
        cd, cs = self._get_ctx(dst), self._get_ctx(src)
        m = self._metric(cd, metric)
        parts = list(parts or PARTS)
        sets = [set(p.split("+")) for p in parts]
        from .engine import LabError

        if any(not s <= set(PARTS) for s in sets):
            raise LabError(f"parts must be from {list(PARTS)} (join with '+'), got {parts}")
        heads = [(int(l), int(h)) for l, h in heads]
        if not heads:
            raise LabError("heads=[[layer, head], ...] required")
        if any(not (0 <= l < self.L and 0 <= h < self.H) for l, h in heads):
            raise LabError(f"head out of range (layers {self.L}, heads {self.H})")
        if align not in ("auto", "position", "map"):
            raise LabError("align must be 'auto', 'position' or 'map'")
        same = len(cd["ids"]) == len(cs["ids"])
        if align == "position" and not same:
            raise LabError("align='position' needs src and dst of equal length; use align='map' (or 'auto')")
        use_map = align == "map" or (align == "auto" and not same)
        dev = self.device
        dpos = self._pos(cd, pos)
        kp_l = self._pos(cd, "all" if kpos is None else kpos)
        info = {"align": "map" if use_map else "position"}
        if not use_map:
            spos = self._map_pos(cd, cs, dpos, pos)
            kp = torch.tensor(kp_l, dtype=torch.long, device=dev)
            s2d = None
        else:
            km = key_map(cs, cd, min_block)
            d2s, s2d = km["d2s"], km["s2d"]
            rows = [(d, d2s[d]) for d in dpos if d2s[d] >= 0]
            if not rows:
                raise LabError(f"none of the query rows {pos!r} has a src counterpart in the key map")
            info.update(km["stats"], rows_dropped=len(dpos) - len(rows), kpos_unmapped=sum(d2s[d] < 0 for d in kp_l))
            dpos, spos = [d for d, _ in rows], [s_ for _, s_ in rows]
            info["pos_src"] = spos
            kp_l = [d for d in kp_l if d2s[d] >= 0]
            kp = torch.tensor(kp_l, dtype=torch.long, device=dev)
        m_sdpa = self._eval_metric(cd, m, [[]])[0]
        layers = sorted({l for l, _ in heads})
        units = [heads] if together else [[hh] for hh in heads]
        dp, sp = torch.tensor(dpos, device=dev), torch.tensor(spos, device=dev)
        with self._pp_mode():
            _PP["capture"] = {l: None for l in layers}
            self._forward([cs["ids"]], [[]], lp_pos=[[]])
            caps, _PP["capture"] = _PP["capture"], None
            base = {l: {"src": caps[l], "dpos": dp, "spos": sp, "kpos": kp} for l in layers}
            unm, bad = {}, []
            if use_map:
                dm = torch.tensor(s2d, dtype=torch.long, device=dev)
                kd, ks = kp, torch.tensor([d2s[d] for d in kp_l], dtype=torch.long, device=dev)
                for l in layers:
                    c = caps[l]
                    base[l].update(dmap=dm, kd=kd, ks=ks, q_new=self._rerot(c["q"][:, sp], dp - sp),
                                   k_new=self._rerot(c["k"][:, ks], kd - ks))
                vis = torch.arange(len(cs["ids"]), device=dev)[None] <= sp[:, None]
                ok = (dm[None] >= 0) & (dm[None] <= dp[:, None])
                for l, h in heads:
                    P = caps[l]["p"][h, sp].float()
                    miss = (1 - (P * ok).sum(-1)).clamp_min(0)
                    un = vis & ~ok
                    unm[(l, h)] = {"head": [l, h], "mass_mean": float(miss.mean()), "mass_max": float(miss.max()),
                                   "n_keys": int(un.any(0).sum()), "n_keys_attended_1pct": int((un & (P >= 0.01)).any(0).sum())}
                    if unm[(l, h)]["mass_mean"] > max_unmapped:
                        bad.append(unm[(l, h)])
                if bad and any("pattern" in s_ for s_ in sets):
                    raise LabError(f"pattern patch rejected: unmapped src attention mass above max_unmapped={max_unmapped} "
                                   f"for {[(b['head'], round(b['mass_mean'], 3)) for b in bad]}; raise max_unmapped or choose "
                                   f"contexts / pos with a better key map (see ops_pattern.key_map)")
            todo = [] if bad else ["pattern", "value", "output"]  # evaluated for the interaction term
            m_dst = self._eval_metric(cd, m, [[]])[0]
            m_src = self._eval_metric(cs, m, [[]])[0]
            den = m_src - m_dst
            rows = []
            for unit in units:
                vals = {}
                for ps in dict.fromkeys(parts + todo):
                    ps_set = set(ps.split("+"))
                    _PP["edits"] = {l: {**base[l], "heads": [(h, ps_set) for ll, h in unit if ll == l]} for l in {l for l, _ in unit}}
                    vals[ps] = self._eval_metric(cd, m, [[]])[0] - m_dst
                    _PP["edits"] = None
                rec = {k: (v / den if abs(den) > 1e-6 else None) for k, v in vals.items()}
                row = {"head": unit[0] if not together else None, "heads": [list(x) for x in unit] if together else None,
                       "recovery": {p: rec[p] for p in parts}, "delta": {p: vals[p] for p in parts},
                       "interaction": (rec["output"] - rec["pattern"] - rec["value"]) if todo and rec["output"] is not None else None}
                if use_map:
                    u = [unm[x] for x in unit]
                    row["unmapped"] = u if together else u[0]
                rows.append({k: v for k, v in row.items() if v is not None})
        res = {"m_dst": m_dst, "m_src": m_src, "m_dst_sdpa": m_sdpa, "attn_impl_gap": m_dst - m_sdpa, "pos": dpos,
               "per_head" if not together else "joint": rows if not together else rows[0]}
        if use_map:
            res["map"] = info
            if bad:
                res["note"] = "interaction skipped: unmapped src attention mass above max_unmapped for " + str([b["head"] for b in bad])
        else:
            res["align"] = "position"
        if self.dtype in HALF:  # the shared noise floor (noise.py) is exactly this gap; keep it for later sweeps on this context
            res["noise_floor"] = abs(m_dst - m_sdpa)
            self._nf_store(cd, m, res["noise_floor"])
        return res
