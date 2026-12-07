"""Position remapping: run a context with custom RoPE position ids (move a span's positions without moving its text).

Mechanism. A context may carry `position_ids` (one int per token). Its `ids` are then `_Tok` objects (an int subclass
holding the token's position in `.pos`), so every row built from the context (`list(c["ids"]) + suffix + candidate`,
slices, repeats) keeps the information without any op having to know about it. `Engine._pad` turns a row into position
ids (tagged token: its own position; untagged token: previous position + 1, so a readout suffix continues after the
context's last token) and a forward pre-hook on `hf.model` hands them to the model. Patching between contexts maps
positions by token index and never looks at position ids, so remapped and plain contexts patch into each other.
"""

from __future__ import annotations


class _Tok(int):
    """A token id that carries its RoPE position id."""
    pos: int


def _tag(ids, pos):
    out = []
    for t, p in zip(ids, pos):
        x = _Tok(int(t))
        x.pos = int(p)
        out.append(x)
    return out


def _runs(pos):
    """[[tok_start, tok_end, pos_start]]: tokens tok_start..tok_end-1 have positions pos_start, pos_start+1, ..."""
    runs = []
    for i, p in enumerate(pos):
        if runs and p == runs[-1][2] + (i - runs[-1][0]):
            runs[-1][1] = i + 1
        else:
            runs.append([i, i + 1, int(p)])
    return runs


class PositionOps:
    """Mixin for Engine (see engine.py for helpers: _pos, _forward, _with_ivs, _cached, _eval_metric, ...)."""

    # ------------------------------------------------------------------ plumbing used by Engine._pad / __init__
    def _install_position_hook(self):
        self._pad_last = None  # (ids tensor handed out by the last _pad call, its position_ids tensor or None)
        self._pos_scope = None  # (ids, position ids) of the remapped context an op_generate / op_trace(ctx=) call is running on
        self.base.register_forward_pre_hook(self._position_hook, with_kwargs=True)
        for nm in ("op_generate", "op_trace"):  # ops that call hf() with their own tensors (ops_trace.py): scope them to the context
            if hasattr(self, nm):
                setattr(self, nm, self._scoped(getattr(self, nm)))

    def _scoped(self, fn):
        """Wrap an op taking `ctx`: while it runs on a remapped context, forwards of that context's tokens get its position ids."""
        import functools
        import inspect

        sig = inspect.signature(fn)

        @functools.wraps(fn)
        def wrapped(*a, **kw):
            try:
                name = sig.bind(*a, **kw).arguments.get("ctx")
            except TypeError:
                name = None
            c = self.ctx.get(name) if isinstance(name, str) else None
            if c is None or c.get("position_ids") is None:
                return fn(*a, **kw)
            old, self._pos_scope = self._pos_scope, ([int(t) for t in c["ids"]], list(c["position_ids"]))
            try:
                return fn(*a, **kw)
            finally:
                self._pos_scope = old
        return wrapped

    def _scope_positions(self, ids, kwargs):
        """position_ids for a forward that did not come from _pad while an op runs on a remapped context: the whole
        context (batch 1, same tokens) gets the context's ids; a 1-token decode step with a KV cache continues at
        last context position + 1 + number of tokens already decoded."""
        import torch

        toks, pos = self._pos_scope
        if ids is None or ids.shape[0] != 1:
            return None
        if ids.shape[1] == len(toks) and ids[0].tolist() == toks:
            return torch.tensor([pos], device=ids.device)
        pkv = kwargs.get("past_key_values")
        if ids.shape[1] == 1 and pkv is not None and pkv.get_seq_length() >= len(toks):
            return torch.tensor([[pos[-1] + 1 + pkv.get_seq_length() - len(toks)]], device=ids.device)
        return None

    def _position_hook(self, mod, args, kwargs):
        """The inner model's one pre-hook. fla and Mamba2 families get no attention_mask: fla layers turn any mask (even all
        ones) into varlen cu_seqlens, and every family is causal with right-padded rows, so dropping it is exact for every
        position the lab reads. Then the position remap below."""
        drop = self.arch.flags.drop_mask and kwargs.get("attention_mask") is not None
        if drop:
            kwargs = dict(kwargs, attention_mask=None)
        out = self._remap_hook(mod, args, kwargs)
        return out if out is not None else ((args, kwargs) if drop else None)

    def _remap_hook(self, mod, args, kwargs):
        """Give the inner model the position ids of the rows built by the latest _pad call (matched by tensor identity, so
        calls that do not come from _pad are untouched). Also supplies an all-ones attention mask when there is none and
        no cache: transformers would otherwise read a position decrease as the start of a packed sequence and cut the
        causal mask, which would change the causal order, not just the RoPE phase."""
        last = getattr(self, "_pad_last", None)
        ids = kwargs.get("input_ids", args[0] if args else None)
        if kwargs.get("position_ids") is not None:
            return None
        if last is not None and last[1] is not None and ids is last[0]:
            pid = last[1]
        elif getattr(self, "_pos_scope", None) is not None:
            pid = self._scope_positions(ids, kwargs)
        else:
            pid = None
        if pid is None:
            return None
        kwargs = dict(kwargs, position_ids=pid)
        if kwargs.get("attention_mask") is None and kwargs.get("past_key_values") is None:
            kwargs["attention_mask"] = ids.new_ones(ids.shape)
        return args, kwargs

    def _row_pos(self, r) -> list[int]:
        """Position ids of one row: tagged tokens carry theirs, untagged ones continue from the previous token."""
        out, p = [], -1
        for t in r:
            p = t.pos if type(t) is _Tok else p + 1
            out.append(p)
        return out

    def _pad_positions(self, rows, T):
        """[B, T] position-id tensor for right-padded rows, or None when no row has a remapped token."""
        import torch

        if not any(type(t) is _Tok for r in rows for t in r):
            return None
        pos = torch.zeros((len(rows), T), dtype=torch.long)
        for i, r in enumerate(rows):
            rp = self._row_pos(r)
            pos[i, : len(rp)] = torch.tensor(rp)
            pos[i, len(rp):] = (rp[-1] if rp else -1) + torch.arange(1, T - len(rp) + 1)  # padding: masked, any value
        return pos.to(self.device)

    def _ctx_pos(self, c: dict) -> list[int]:
        return list(c["position_ids"]) if c.get("position_ids") is not None else list(range(len(c["ids"])))

    def _aligned(self, pos: list[int], P: list[int], Q: list[int], align: str) -> list[int]:
        """New positions for tokens P: the positions (in `pos`) of tokens Q, aligned at the end or start. Spans of
        different length: the extra tokens of P continue with step 1 beyond Q's first (align end) / last (align start)
        position; a longer Q just contributes the part that lines up."""
        n, m = len(P), len(Q)
        if align == "end":
            return [pos[Q[m - (n - j)]] if n - j <= m else pos[Q[0]] - (n - j - m) for j in range(n)]
        if align == "start":
            return [pos[Q[j]] if j < m else pos[Q[-1]] + (j - m + 1) for j in range(n)]
        raise ValueError(f"align must be 'end' or 'start', got {align!r}")

    # ------------------------------------------------------------------ ops
    def op_ctx_positions(self, name: str, base: str, moves: list):
        """Create context <name> = copy of <base> (same token ids, spans, metric, causal mask) whose tokens get changed
        RoPE position ids. Every other op (run, compare, patch_sweep, head_sweep, atp, attn, qk_attrib, ...) then
        works on <name> unchanged, and patching between <name> and a plain context maps positions by token index.
        moves (applied in order, each reading the position ids left by the previous one; a position spec is anything
        ops accept: span name, 'all', int, list, 'after:<span>', ...):
          {"span": "obs", "to_span": "self", "align": "end"|"start"}   obs gets the position ids self has (default align
              end: last token to last token). Spans of different length: obs's extra tokens continue with step 1 before
              self's first position (align end) or after self's last (align start); a longer self is cut to what aligns.
          {"span": "obs", "shift": k}                                   add k to the position ids of obs (k may be negative)
          {"swap": ["obs", "self"], "align": "end"}                      each gets the other's position ids (both read before
              either is written; the 'to_span' alignment rules apply when lengths differ)
        What this means. RoPE rotates query and key by their position ids, so attention scores depend only on position
        DIFFERENCES between query and key. Ids may repeat or be non-monotonic: two tokens with the same id have zero
        relative offset, a later token with a smaller id looks 'earlier' to RoPE. Nothing else changes: the causal
        order is untouched (a token still sees exactly the tokens before it in the sequence, whatever their ids), text
        and spans are the same, and readout suffix/candidate tokens continue from the last token's id + 1. So this
        isolates RoPE distance (and, if you move a span past/over others, RoPE order) from content and from causal
        order. Shifting ALL positions by one constant changes nothing (relative offsets only, up to fp error) -- a useful
        control. Works in every op, including generate (run(generate=N), op_generate and op_trace(ctx=...) on a remapped
        context use its position ids; op_trace only for forwards that feed the context's own tokens to the model, a snippet
        that builds other inputs or passes position_ids itself is on its own). Contexts derived from <name> by other ops
        keep the position ids of the tokens they copy but not the position_ids field, so ctx_positions_show
        reports them as default: re-run ctx_positions_show on <name> only. ctx_show of a long context needs a range, use
        ctx_positions_show to inspect remaps. Cost: no forward unless the base has a metric, then 2 forwards (reported as metric_base / metric_remapped)."""
        self._need("rope_positions", "ctx_positions")
        from .engine import LabError

        b = self._get_ctx(base)
        if not isinstance(moves, list):
            raise LabError("moves must be a list of move dicts")
        pos, T = self._ctx_pos(b), len(b["ids"])
        for k, mv in enumerate(moves):
            if not isinstance(mv, dict):
                raise LabError(f"move {k} must be a dict")
            kinds = [x for x in ("swap", "to_span", "shift") if x in mv]
            if len(kinds) != 1 or set(mv) - {"swap", "to_span", "shift", "span", "align"}:
                raise LabError(f"move {k} {mv!r}: give exactly one of swap | to_span | shift (to_span and shift also need 'span'), "
                               "optional 'align'")
            align = mv.get("align", "end")
            if align not in ("end", "start"):
                raise LabError("align must be 'end' or 'start'")
            new = list(pos)
            if kinds[0] == "swap":
                if not isinstance(mv["swap"], (list, tuple)) or len(mv["swap"]) != 2:
                    raise LabError("swap needs two position specs, e.g. ['obs', 'self']")
                A, B = (self._pos(b, s) for s in mv["swap"])
                if set(A) & set(B):
                    raise LabError("swap groups overlap")
                for P, Q in ((A, B), (B, A)):
                    for i, v in zip(P, self._aligned(pos, P, Q, align)):
                        new[i] = v
            else:
                if "span" not in mv:
                    raise LabError(f"move {k}: 'span' missing")
                P = self._pos(b, mv["span"])
                if kinds[0] == "shift":
                    if isinstance(mv["shift"], bool) or not isinstance(mv["shift"], int):
                        raise LabError("shift must be an int")
                    for i in P:
                        new[i] += mv["shift"]
                else:
                    Q = self._pos(b, mv["to_span"])
                    for i, v in zip(P, self._aligned(pos, P, Q, align)):
                        new[i] = v
            pos = new
        self._drop_cache(name)
        self.ctx[name] = {**{k: (dict(v) if isinstance(v, dict) else list(v) if isinstance(v, list) else v)
                             for k, v in b.items() if k not in ("ids", "position_ids")},
                          "name": name, "ids": _tag(b["ids"], pos), "position_ids": pos,
                          "meta": {**(b.get("meta") or {}), "positions_of": base, "moves": moves}}
        out = self.op_ctx_positions_show(name)
        out["len"] = T
        try:
            m = self._metric(b, None)
            out["metric_base"], out["metric_remapped"] = self._eval_metric(b, m, [[]])[0], self._eval_metric(self.ctx[name], m, [[]])[0]
        except LabError:  # no metric on the context, or a metric name the context cannot score: positions are still set
            pass
        return out

    def op_ctx_positions_show(self, name: str):
        """Position ids of a context. 'runs' = [[tok_start, tok_end, pos_start]]: tokens tok_start..tok_end-1 have position
        ids pos_start, pos_start+1, ... (a plain context is one run [[0, T, 0]]); 'spans' gives the same per named span
        (first/last position id and runs). 'default' is true when the ids are arange(T). Flags: non_monotonic (some
        token has a smaller id than the one before it), repeated_ids (count of tokens sharing an id with another)."""
        self._need("rope_positions", "ctx_positions_show")
        c = self._get_ctx(name)
        pos, T = self._ctx_pos(c), len(c["ids"])
        sp = {}
        for k, (s, e) in c["spans"].items():
            sp[k] = {"tokens": [s, e], "pos_first": pos[s] if e > s else None, "pos_last": pos[e - 1] if e > s else None,
                     "runs": [[a + s, b + s, p] for a, b, p in _runs(pos[s:e])]}
        return {"name": name, "default": pos == list(range(T)), "runs": _runs(pos), "spans": sp,
                "non_monotonic": any(b < a for a, b in zip(pos, pos[1:])), "repeated_ids": T - len(set(pos)),
                "min_position": min(pos) if pos else None, "max_position": max(pos) if pos else None,
                "remapped_from": (c.get("meta") or {}).get("positions_of")}
