"""Noise floor of the metric in bf16 / fp16 results.

In a half-precision model the metric (a logit difference, a log-prob margin, a probe value) is quantised (~0.125-0.25 at logit
magnitude ~20) and its error accumulates over layers, so an effect smaller than that is not an effect. For the ops listed in
SPECS, `Engine.call` adds, when the engine runs in bfloat16 / float16:

  noise_floor    |metric(normal attention) - metric(eager attention)| on the clean destination context: the same number
                 computed by two mathematically identical paths (the model's SDPA forward and a hand-written eager attention
                 forward), so the gap is pure rounding. One sample, not a bound: read it as the size of the rounding noise.
  below_noise    per item (parallel to the op's `recovery` / `top` / ... lists, or a bool inside each row): |effect| <
                 noise_floor (recoveries are compared against noise_floor / |m_src - m_dst|); null where the value is NaN or
                 a recovery does not exist (m_src == m_dst).
  n_below_noise  how many items are below the noise floor (the primary `below_noise`).

In float32 nothing is added (identities hold to ~1e-5; the measurement costs forwards). The floor is measured once per
(context, metric, dtype, weights state) and cached, at the cost of at most two extra forwards, the clean SDPA one usually taken
from the op's own clean evaluation: a second sweep on the same context pays nothing. Where no second path exists (models that
run eager attention throughout, linear-recurrent / hybrid families) `noise_floor` is null with a `noise_floor_note`."""

from __future__ import annotations

import json


HALF = ("bfloat16", "float16")
RAW_FLAT = 1e-6  # |m_src - m_dst| below this: no recovery fraction exists (the engine's own cut-off)

# op -> [(result key, shape, unit, flag key)]. shape: num (a number, or a list / grid of numbers), rows ([.., .., value] rows: the
# value is the last element), dict ({name: number}), dicts (a list of dicts, or one dict, with the number under `field`:
# "dicts:score"), delta_dicts (rows whose `delta` is {part: number}: head_part_patch). unit: recovery (compared against
# noise_floor / |m_src - m_dst|) | delta (raw metric units) | recovery_or_raw (atp: raw metric change when m_src == m_dst).
SPECS: dict[str, list[tuple]] = {
    "run": [],  # custom: metric_intervened - metric
    "compare": [],
    "patch_sweep": [("recovery", "num", "recovery", "below_noise")],
    "head_sweep": [("top", "rows", "recovery", "below_noise"), ("per_head", "rows", "recovery", "below_noise"),
                   ("recovery", "num", "recovery", "below_noise")],
    "ablate_sweep": [("top", "rows", "delta", "below_noise")],
    "atp": [("top", "rows", "recovery_or_raw", "below_noise"), ("recovery_est", "num", "recovery_or_raw", "below_noise"),
            ("edges", "dicts:score", "recovery_or_raw", "below_noise")],
    "path_patch": [("effect", "num", "delta", "below_noise")],
    "path_sweep": [("top_effect", "num", "delta", "below_noise")],
    "head_part_patch": [("per_head", "delta_dicts", "delta", "below_noise"), ("joint", "delta_dicts", "delta", "below_noise")],
    "kernel_sweep": [("per_head", "rows", "recovery", "below_noise"), ("sets", "dict", "recovery", "below_noise"),
                     ("top", "rows", "recovery", "below_noise"), ("recovery", "num", "recovery", "below_noise")],
    "state_sweep": [("top", "rows", "delta", "below_noise"), ("sets", "dict", "delta", "below_noise"),
                    ("change", "num", "delta", "below_noise_change")],
    "conv_sweep": [("top", "rows", "delta", "below_noise")],
}
# ops whose noise is measured on the first metric evaluation (the destination's clean value) rather than on an edited one
CLEAN_PAIR = {"atp", "path_patch", "path_sweep"}


def doc_line(op: str) -> str:
    """The paragraph appended to an op's help text."""
    keys = [f"`{s[0]}`" for s in SPECS[op]]
    if op == "run":
        items = " and `below_noise` (|metric_intervened - metric| < noise_floor) with `n_below_noise`"
    elif any(s[1] == "delta_dicts" for s in SPECS[op]):
        items = " and, inside each row, `below_noise` {part: |delta| < noise_floor} (`n_below_noise` counts them)"
    elif keys:
        items = f" and `below_noise` (per item, parallel to {' / '.join(keys)}; |effect| < noise_floor) with `n_below_noise`"
    else:
        items = ""
    return (f"\n        Noise floor: in a bfloat16 / float16 model the result also carries `noise_floor` (|metric via SDPA - metric via eager "
            f"attention| on the clean destination context: pure rounding, one sample; cached per context / metric / weights state)"
            f"{items}; an effect below it is not distinguishable from bf16 noise. Not added in float32; `noise_floor` is null (with "
            f"a note) when no second attention path exists (eager-only or recurrent models). See noise.py.")


def document_ops(cls) -> None:
    """Append the noise-floor paragraph to the docstrings of the ops in SPECS."""
    for op in SPECS:
        fn = getattr(cls, f"op_{op}", None)
        if fn is not None and fn.__doc__ and "Noise floor:" not in fn.__doc__:
            fn.__doc__ = fn.__doc__.rstrip() + doc_line(op)


def _flag(v, thr):
    """|v| < thr as a bool; None for NaN / a missing value / no threshold."""
    if thr is None or v is None:
        return None
    v = float(v)
    return None if v != v else bool(abs(v) < thr)


def _count(flags):
    if isinstance(flags, list):
        return sum(_count(f) for f in flags)
    if isinstance(flags, dict):
        return sum(_count(f) for f in flags.values())
    return 1 if flags is True else 0


def _num(v, thr):
    if isinstance(v, (list, tuple)):
        return [_num(x, thr) for x in v]
    if isinstance(v, dict):
        return {k: _num(x, thr) for k, x in v.items()}
    return _flag(v, thr)


class NoiseOps:
    """Mixin for Engine: records the metric evaluations of the running call and decorates the result (see module docstring)."""

    # ---------------------------------------------------------------- recording (called by Engine._eval_metric)
    def _nf_begin(self):
        self._nf_seen = {}

    def _nf_end(self):
        self.__dict__.pop("_nf_seen", None)

    @staticmethod
    def _nf_mkey(m):
        return json.dumps(m, sort_keys=True, default=str)

    def _nf_ctx_key(self, c, m):
        """Cache key of one (context, metric): the context's tokens (and remapped positions), the metric, the dtype and attention
        implementation, and the weights state (Engine.cache.clear() runs after every weight change; legacy edits by name)."""
        ids = c.get("ids") or []
        return (c.get("name"), hash(tuple(int(t) for t in ids)), repr(c.get("position_ids")), self._nf_mkey(m), self.dtype,
                self.attn_impl, self.cache.gen, tuple(sorted(self.orig_weights)))

    def _nf_note(self, c, m, iv_sets, vals):
        seen = getattr(self, "_nf_seen", None)
        if seen is None or getattr(self, "_nf_busy", False):
            return
        k = self._nf_ctx_key(c, m)
        e = seen.setdefault(k, {"c": c, "m": m, "edited": False, "order": len(seen), "clean": None, "gen": None})
        if any(len(ivs) for ivs in iv_sets):
            e["edited"] = True
        if e["clean"] is None and iv_sets and not len(iv_sets[0]) and self.hf.config._attn_implementation == self.attn_impl \
                and self._plain_forward():  # the SDPA value of the unedited context, for the noise measurement
            e["clean"], e["gen"] = float(vals[0]), self.cache.gen

    # ---------------------------------------------------------------- measuring
    def _nf_measure(self, c, m, clean=None):
        """(noise floor or None, note). |SDPA clean - eager clean| of the metric on context c."""
        fam = self.arch.family
        if fam != "hf_softmax":
            return None, f"no second attention path for {fam} models (the floor is the eager-vs-SDPA gap)"
        if self.attn_impl == "eager":
            return None, "this model runs eager attention throughout: no second attention path to compare"
        self._nf_busy = True
        try:
            if clean is None:
                clean = self._eval_metric(c, m, [[]])[0]
            self.hf.set_attn_implementation("eager")
            try:
                eager = self._eval_metric(c, m, [[]])[0]
            finally:
                self.hf.set_attn_implementation(self.attn_impl)
        except Exception as e:  # a metric the eager path cannot evaluate: no floor, not a failed call
            return None, f"not measurable for this metric ({type(e).__name__}: {str(e)[:120]})"
        finally:
            self._nf_busy = False
        return abs(float(clean) - float(eager)), None

    def _nf_get(self, e):
        """Cached noise floor of one recorded (context, metric): (value or None, note or None)."""
        k = self._nf_ctx_key(e["c"], e["m"])
        cache = self.__dict__.setdefault("_nf_cache", {})
        if k not in cache:
            clean = e["clean"] if e["clean"] is not None and e["gen"] == self.cache.gen else None
            cache[k] = self._nf_measure(e["c"], e["m"], clean)
        return cache[k]

    def _nf_store(self, c, m, value):
        """Record a floor an op measured itself (head_part_patch's |m_dst eager - m_dst sdpa|) so later calls reuse it."""
        self.__dict__.setdefault("_nf_cache", {})[self._nf_ctx_key(c, m)] = (float(value), None)

    # ---------------------------------------------------------------- decorating the result
    def _nf_attach(self, op: str, res):
        """Add noise_floor / below_noise / n_below_noise to the result of `op` (Engine.call; bf16 / fp16 only)."""
        seen = getattr(self, "_nf_seen", None)
        if not isinstance(res, dict) or self.dtype not in HALF or not seen:
            return res
        ents = sorted(seen.values(), key=lambda e: e["order"])
        use = [e for e in ents if e["edited"]] if op not in CLEAN_PAIR else []
        use = use or ents[:1]
        got = {}
        note = None
        pre = res.get("noise_floor")  # measured by the op itself
        for e in use:
            v, n = self._nf_get(e)
            if v is not None:
                got[e["c"].get("name")] = v
            note = note or n
        out = dict(res)
        if pre is not None:
            nf = float(pre)
        elif got:
            nf = max(got.values())
            if len(got) > 1:
                out["noise_floor_by_ctx"] = got
        else:
            out["noise_floor"] = None
            out["noise_floor_note"] = note
            return out
        out["noise_floor"] = nf
        self._nf_flags(op, out, nf)
        return out

    def _nf_flags(self, op, out, nf):
        den = None
        if "m_src" in out and "m_dst" in out:
            den = abs(out["m_src"] - out["m_dst"])
        elif op == "run":
            if "metric_intervened" in out:
                out["below_noise"] = _flag(out["metric_intervened"] - out["metric"], nf)
                out["n_below_noise"] = int(out["below_noise"] is True)
            return
        n = None
        for key, shape, unit, flag in SPECS.get(op, []):
            if key not in out or out[key] is None:
                continue
            if unit == "delta":
                thr = nf
            elif den is not None and den > RAW_FLAT:
                thr = nf / den
            else:
                thr = nf if unit == "recovery_or_raw" and den is not None else None  # raw metric change when src == dst (atp)
            v = out[key]
            if shape == "num":
                fl = _num(v, thr)
            elif shape == "rows":
                fl = [_flag(r[-1], thr) for r in v]
            elif shape == "dict":
                fl = {k: _flag(x, thr) for k, x in v.items()}
            elif shape.startswith("dicts:"):
                f = shape.split(":")[1]
                fl = [_flag(r.get(f), thr) for r in v]
            else:  # delta_dicts: each row's `delta` {part: number} -> a `below_noise` {part: bool} inside the row
                rows = v if isinstance(v, list) else [v]
                cnt = 0
                new = []
                for r in rows:
                    b = {p: _flag(x, thr) for p, x in (r.get("delta") or {}).items()}
                    cnt += _count(b)
                    new.append({**r, "below_noise": b})
                out[key] = new if isinstance(v, list) else new[0]
                n = (n or 0) + cnt if flag == "below_noise" else n
                continue
            out[flag] = fl
            if flag == "below_noise":
                n = (n or 0) + _count(fl)
        if n is not None:
            out["n_below_noise"] = n
