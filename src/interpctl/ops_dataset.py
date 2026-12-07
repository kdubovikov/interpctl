"""Generic datasets, metrics and the generalised edit gate: any list of contexts with groups, scored by a contrast set, a
probe or a repeat (n-gram continuation) readout, and edit_eval, which gates an edit session on them.

A dataset is a list of registered contexts (made from texts/chats by dataset_add, or taken from existing contexts by
dataset_from_contexts) with a bootstrap group and a source id per item (the claim checker's independent unit). A metric spec says what to read at the end of a context; the
single evaluation path `_ds_values` serves dataset_eval and the gate, so a gate number is exactly the number the
primitives give before and after the edit."""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .ops_edit import _apply_diff, _delta

KINDS = ("contrast", "probe", "repeat")
POOLS = ("logsumexp", "max")
KEYS = {"contrast": {"kind", "suffix", "a", "b", "pool"}, "probe": {"kind", "probe", "layer", "pos"},
        "repeat": {"kind", "n", "pos", "mode"}}
GENERIC_THRESHOLD_KEYS = ("min_target", "target_ci_excludes_zero", "max_kl", "max_capability_drop", "min_control_ratio")
PER_ITEM_CAP = 5000  # default per-item rows inlined in a result (per_item_limit=); the full array is always saved


def _limit(n) -> int:
    """per_item_limit: rows inlined (0 = all)."""
    from .engine import LabError

    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise LabError("per_item_limit must be an int >= 0 (0 = no limit)")
    return n


def _pool(xs: list, how: str) -> float:
    """max, or log of the summed probabilities (float64; one element gives it back exactly)."""
    if how == "max":
        return max(xs)
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def _ci(groups, x, n_boot: int):
    """95% cluster-bootstrap CI of mean(x) resampling groups; None with a single group."""
    from ._util import cluster_bootstrap

    g = np.asarray(groups)
    if len(set(g.tolist())) < 2:
        return None
    return cluster_bootstrap(g, lambda i: float(x[i].mean()), int(n_boot))


def _sd(x) -> float:
    return float(np.std(x, ddof=1)) if len(x) > 1 else 0.0


def _subst(x, p: str):
    """Replace '{p}' (the item's context name) in every string of a JSON-like structure, e.g. src='{p}'."""
    if isinstance(x, str):
        return x.replace("{p}", p)
    if isinstance(x, list):
        return [_subst(v, p) for v in x]
    if isinstance(x, dict):
        return {k: _subst(v, p) for k, v in x.items()}
    return x


def _json(x):
    """JSON-safe copy of metadata (anything else becomes a string)."""
    return json.loads(json.dumps(x, default=str))


class DatasetOps:
    """Mixin for Engine (see engine.py for helpers: _pos, _forward, _with_ivs, _cached, _eval_metric, ...)."""

    # ------------------------------------------------------------------ state
    @property
    def datasets(self) -> dict:
        """name -> {"name", "note", "created", "n", "items", "default_metric", "owned", "prefix"}."""
        return self.__dict__.setdefault("_datasets", {})

    @property
    def metrics(self) -> dict:
        """name -> validated metric spec (metric_add)."""
        return self.__dict__.setdefault("_metrics", {})

    def _ds(self, name: str) -> dict:
        from .engine import LabError

        if name not in self.datasets:
            raise LabError(f"unknown dataset {name!r}; have {sorted(self.datasets)}")
        return self.datasets[name]

    def _ds_ctx(self, it: dict) -> dict:
        from .engine import LabError

        c = self.ctx.get(it["ctx"])
        if c is None:
            raise LabError(f"dataset item {it['i']}: context {it['ctx']!r} no longer exists (dropped?)")
        self._claim_read_item(it, c)  # every computation on a dataset item goes through here: the item counts as seen
        return c

    def _ds_drop(self, name: str) -> dict:
        """Forget a dataset; contexts made by dataset_add go too (with their caches), contexts it only referenced stay."""
        ds = self.datasets.pop(name, None)
        if ds is None:
            return {"n": 0, "contexts_dropped": 0}
        k = 0
        if ds.get("owned"):
            for it in ds["items"]:
                if self.ctx.pop(it["ctx"], None) is not None:
                    k += 1
                self._drop_cache(it["ctx"])
        memo = self.__dict__.get("_gate_base", {})
        for key in [k_ for k_ in memo if k_.startswith(json.dumps(["ds_rows", name]).rstrip("]"))]:
            del memo[key]
        return {"n": ds["n"], "contexts_dropped": k}

    # ------------------------------------------------------------------ metric specs
    def _ds_norm(self, spec) -> dict:
        """Validate a metric spec dict and return it normalised (kind set, candidate lists). LabError names the key."""
        from .engine import LabError

        if not isinstance(spec, dict):
            raise LabError(f"metric spec must be a dict (or a name registered with metric_add), got {type(spec).__name__}")
        kind = spec.get("kind")
        if kind is None:
            kind = ("probe" if "probe" in spec else "repeat" if ("n" in spec or "mode" in spec) else
                    "contrast" if ("a" in spec or "b" in spec) else None)
            if kind is None:
                raise LabError("metric spec needs 'kind' (contrast | probe | repeat) or keys that imply it (a/b, probe, n)")
        if kind not in KINDS:
            raise LabError(f"metric key 'kind': {kind!r} not one of {KINDS}")
        bad = sorted(set(spec) - KEYS[kind])
        if bad:
            raise LabError(f"metric key {bad[0]!r} is not valid for kind {kind!r}; keys: {sorted(KEYS[kind])}")
        if kind == "probe":
            if "probe" not in spec or "layer" not in spec:
                raise LabError("probe metric needs 'probe' (direction name or vector) and 'layer'")
            pr = spec["probe"]
            if isinstance(pr, str):
                if pr not in self.dirs:
                    raise LabError(f"metric key 'probe': unknown direction {pr!r}; have {sorted(self.dirs)}")
            elif not (isinstance(pr, list) and pr and all(isinstance(x, (int, float)) for x in pr)):
                raise LabError("metric key 'probe' must be a direction name or a list of numbers")
            l = int(spec["layer"])
            if not 0 <= l < self.L:
                raise LabError(f"metric key 'layer': {l} outside 0..{self.L - 1}")
            return {"kind": "probe", "probe": pr, "layer": l, "pos": spec.get("pos", "decision")}
        if kind == "repeat":
            n, mode = spec.get("n", 3), spec.get("mode", "last")
            if isinstance(n, bool) or not isinstance(n, int) or n < 1:
                raise LabError(f"metric key 'n': {n!r} must be an integer >= 1")
            if mode not in ("last", "any"):
                raise LabError(f"metric key 'mode': {mode!r} must be 'last' or 'any'")
            return {"kind": "repeat", "n": n, "pos": spec.get("pos", "decision"), "mode": mode}
        out = {"kind": "contrast", "suffix": spec.get("suffix", ""), "pool": spec.get("pool", "logsumexp")}
        if not isinstance(out["suffix"], str):
            raise LabError("metric key 'suffix' must be a string")
        if out["pool"] not in POOLS:
            raise LabError(f"metric key 'pool': {out['pool']!r} must be one of {POOLS}")
        for side in ("a", "b"):
            v = spec.get(side)
            v = [v] if isinstance(v, str) else v
            if not isinstance(v, list) or not v or not all(isinstance(x, str) for x in v):
                raise LabError(f"metric key {side!r} must be a non-empty string or list of strings")
            if len(set(v)) != len(v):
                raise LabError(f"metric key {side!r} has duplicate candidates: {v}")
            for x in v:
                if not self._enc(x) or x == "":
                    raise LabError(f"metric key {side!r}: candidate {x!r} tokenises to zero tokens")
            out[side] = list(v)
        if out["pool"] == "logsumexp" and set(out["a"]) & set(out["b"]):
            raise LabError(f"metric keys 'a' and 'b' overlap ({sorted(set(out['a']) & set(out['b']))}); allowed only with pool='max'")
        return out

    @staticmethod
    def _ds_warnings(spec: dict) -> list[str]:
        if spec.get("kind") == "contrast" and set(spec["a"]) & set(spec["b"]):
            return [f"candidate sets overlap ({sorted(set(spec['a']) & set(spec['b']))}); with pool='max' the value is a max-vs-max contrast"]
        return []

    def _ds_check_metric(self, m):
        """A metric argument stored on a dataset or item: names are kept as names, dicts are validated and normalised."""
        from .engine import LabError

        if isinstance(m, str):
            if m not in self.metrics:
                raise LabError(f"unknown metric name {m!r}; registry: {sorted(self.metrics)}")
            return m
        return self._ds_norm(m)

    def _ds_spec(self, c: dict, m) -> dict:
        """Resolved, normalised spec of metric argument `m` (dict | registry name) on context c."""
        from .engine import LabError

        if isinstance(m, str):
            if m not in self.metrics:
                raise LabError(f"unknown metric name {m!r}; registry: {sorted(self.metrics)}")
            return dict(self.metrics[m])
        return self._ds_norm(m)

    def _ds_resolve(self, ds: dict | None, it: dict | None, c: dict, metric) -> dict:
        """metric argument, else the item's metric, else the dataset default, else the context's own metric."""
        from .engine import LabError

        m = metric
        if m is None and it is not None:
            m = it.get("metric")
        if m is None and ds is not None:
            m = ds.get("default_metric")
        if m is None:
            m = c.get("metric")
        if m is None:
            raise LabError(f"no metric for context {c['name']!r}: pass metric=, give the dataset / item a metric, or set one on the context")
        return self._ds_spec(c, m)

    @staticmethod
    def _ds_public(m: dict) -> dict:
        """Spec for results (a probe given as a raw vector is summarised)."""
        if m.get("kind") == "probe" and not isinstance(m["probe"], str):
            return {**m, "probe": f"<vector len {len(m['probe'])}>"}
        return m

    def _ds_metric_summary(self, ds: dict, metric):
        """The resolved metric over all items: the spec when it is the same everywhere, "mixed" when kinds differ."""
        specs = {}
        for it in ds["items"]:
            sp = self._ds_resolve(ds, it, self._ds_ctx(it), metric)
            specs.setdefault(json.dumps(self._ds_public(sp), sort_keys=True), sp)
        if len(specs) == 1:
            return self._ds_public(next(iter(specs.values())))
        kinds = {sp["kind"] for sp in specs.values()}
        return "mixed" if len(kinds) > 1 else {**self._ds_public(next(iter(specs.values()))), "n_distinct_specs": len(specs)}

    def op_metric_add(self, name: str, spec: dict):
        """Validate and register a metric spec under `name`; anywhere a `metric` argument is accepted (dataset_add,
        dataset_eval, edit_eval, per-item "metric", and run / compare / sweeps for single-candidate contrasts and probes) the name resolves to it. Specs (`kind` may be omitted when the
        keys imply it):
          contrast {"suffix": "", "a": " Yes" | [" Yes", " yes"], "b": " No" | [...], "pool": "logsumexp"|"max"}
            value = pool over a of logp(candidate | ctx + suffix) - pool over b of the same, teacher-forced; a candidate's
            logp is the sum over its tokens; logsumexp = log of the summed probabilities (default), max = best candidate.
            One single-token candidate per side is exactly the engine's readout {"suffix","a","b"} (also accepted as is).
            Candidate sets must be non-empty with no duplicates and no empty strings; a and b may overlap only with pool=max.
          probe {"probe": <direction name or vector>, "layer": l, "pos": <position spec>}: the engine's probe metric.
          repeat {"n": 3, "pos": "decision", "mode": "last"|"any"}: log-probability that the next token continues an
            earlier occurrence of the trailing n-gram (the n tokens ending at the single readout position p). With
            mode=last the most recent earlier occurrence's continuation token, with mode=any the logsumexp over the
            distinct continuations of all earlier occurrences. No earlier occurrence -> the item's value is None
            (skipped, never 0). Nothing is appended to the context. dataset_eval also reports top_is_repeat (the argmax
            next token is the last occurrence's continuation).
        Re-registering a name replaces the spec. A LabError names the bad key.
        Returns {"metric", "spec", "warnings"}. Cost: none (tokenises candidates)."""
        from .engine import LabError

        if not name or not isinstance(name, str):
            raise LabError(f"metric name {name!r} must be a non-empty string")
        sp = self._ds_norm(spec)
        self.metrics[name] = sp
        return {"metric": name, "spec": self._ds_public(sp), "warnings": self._ds_warnings(sp)}

    def op_metric_show(self, name: str | None = None):
        """metric_show(): list the registered metrics (name -> kind and spec). metric_show(name): that metric's spec."""
        from .engine import LabError

        if name is None:
            return {"metrics": {k: self._ds_public(v) for k, v in self.metrics.items()}}
        if name not in self.metrics:
            raise LabError(f"unknown metric {name!r}; registry: {sorted(self.metrics)}")
        return {"metric": name, "spec": self._ds_public(self.metrics[name])}

    # ------------------------------------------------------------------ building datasets
    def op_dataset_add(self, name: str, items: list | None = None, path: str | None = None, chat: bool = False,
                       spans: dict | None = None, metric=None, note: str = "", prefix: str | None = None):
        """Register a dataset of n contexts named <prefix>_<i> (prefix defaults to name) through ctx_add and remember them
        under `name`. Give exactly one of items (a list) or path (a .jsonl file, one item per line). An item is a string
        (plain text; with chat=True a single user message rendered with the chat template, generation prompt added,
        thinking disabled; chat=True applies to dict items with "text" as well) or a dict with any of: "text" | "chat"
        (a list of {role, content}), "spans" (per item, the forms ctx_add takes), "group" (string; the bootstrap
        cluster, default str(i)), "source" (string; the independent unit the item was drawn from, e.g. a document or
        template instance: claim_register / claim_test use it as the cluster and as the unit of "unseen"; default the
        item's group when one was given, else "<name>/<i>"), "metric" (per-item metric spec or name, see metric_add),
        "meta" (anything JSON; its keys are item fields for claim placeholders and `where` filters), "id" (kept in meta["id"]). Dataset-level spans ({name: substring}) are applied to every item whose rendered text contains
        the substring (items without it simply get no such span; n_missing_spans counts them); an item's own span of the same
        name wins. metric = the dataset's default metric (spec or registry name). Re-registering a name drops
        the old dataset and its contexts first. Empty texts, items longer than the model's max_position_embeddings and
        existing unrelated contexts with the same names are LabErrors (nothing stays registered then).
        Returns {"dataset", "n", "contexts": first 5 names, "n_missing_spans", "lengths": {min, max, mean}, "warnings"}.
        Cost: tokenisation only, no forward pass."""
        from .engine import LabError

        if (items is None) == (path is None):
            raise LabError("give exactly one of items= or path=")
        if path is not None:
            p = Path(path)
            if not p.is_file():
                raise LabError(f"no such file {path}")
            raw = []
            for ln, line in enumerate(p.read_text().splitlines(), 1):
                if line.strip():
                    try:
                        raw.append(json.loads(line))
                    except json.JSONDecodeError as e:
                        raise LabError(f"{path} line {ln}: not JSON ({e})")
        else:
            raw = list(items)
        if not raw:
            raise LabError("empty dataset")
        if not name:
            raise LabError("dataset name is empty")
        prefix = prefix or name
        default = None if metric is None else self._ds_check_metric(metric)
        parsed = [self._ds_parse_item(i, r, chat) for i, r in enumerate(raw)]
        old = self.datasets.get(name)
        owned_old = {it["ctx"] for it in old["items"]} if old and old.get("owned") else set()
        for i in range(len(parsed)):  # never overwrite contexts the dataset does not own
            if f"{prefix}_{i}" in self.ctx and f"{prefix}_{i}" not in owned_old:
                raise LabError(f"context {prefix}_{i} already exists and belongs to no dataset of this name; choose another prefix=")
        self._ds_drop(name)
        lim = getattr(self.hf.config, "max_position_embeddings", None)
        made, rows, miss, lens, warn = [], [], {k: 0 for k in (spans or {})}, [], []
        try:
            for i, it in enumerate(parsed):
                cname = f"{prefix}_{i}"
                if it["chat"] is not None:
                    text = self.tok.apply_chat_template(it["chat"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                else:
                    text = it["text"]
                sp = {}
                for k, sub in (spans or {}).items():
                    if isinstance(sub, str) and sub in text:
                        sp[k] = sub
                    else:
                        miss[k] += 1
                sp.update(it["spans"] or {})
                kw = {"chat": it["chat"]} if it["chat"] is not None else {"text": text}
                made.append(cname)
                r = self.op_ctx_add(cname, spans=sp or None, **kw)
                if lim is not None and r["len"] > lim:
                    raise LabError(f"item {i}: {r['len']} tokens exceed max_position_embeddings={lim}")
                lens.append(r["len"])
                meta = {"id": it["id"]} if it["id"] is not None else {}
                if isinstance(it["meta"], dict):
                    meta.update(it["meta"])
                elif it["meta"] is not None:
                    meta["value"] = it["meta"]
                self.ctx[cname]["meta"] = {"dataset": name, "item": i}
                rows.append({"i": i, "ctx": cname, "group": it["group"] if it["group"] is not None else str(i),
                             "source": it["source"] if it["source"] is not None else it["group"] if it["group"] is not None else f"{name}/{i}",
                             "meta": _json(meta), "metric": None if it["metric"] is None else self._ds_check_metric(it["metric"])})
        except Exception:
            for cname in made:
                self.ctx.pop(cname, None)
                self._drop_cache(cname)
            raise
        for sp in [default, *[r["metric"] for r in rows]]:
            if isinstance(sp, dict):
                warn += self._ds_warnings(sp)
        self.datasets[name] = {"name": name, "note": note, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "n": len(rows), "items": rows,
                               "default_metric": default, "owned": True, "prefix": prefix}
        return {"dataset": name, "n": len(rows), "contexts": made[:5], "n_missing_spans": miss,
                "lengths": {"min": min(lens), "max": max(lens), "mean": float(np.mean(lens))}, "warnings": sorted(set(warn))}

    @staticmethod
    def _ds_parse_item(i: int, r, chat: bool) -> dict:
        from .engine import LabError

        d = {"text": None, "chat": None, "spans": None, "group": None, "source": None, "metric": None, "meta": None, "id": None}
        if isinstance(r, str):
            r = {"text": r}
        if not isinstance(r, dict):
            raise LabError(f"item {i}: must be a string or a dict, got {type(r).__name__}")
        if ("text" in r) == ("chat" in r):
            raise LabError(f"item {i}: needs exactly one of 'text' or 'chat'")
        if "text" in r:
            if not isinstance(r["text"], str) or not r["text"].strip():
                raise LabError(f"item {i}: empty text")
            if chat:
                d["chat"] = [{"role": "user", "content": r["text"]}]
            else:
                d["text"] = r["text"]
        else:
            msgs = r["chat"]
            if not isinstance(msgs, list) or not msgs or not all(isinstance(m, dict) and m.get("content") for m in msgs):
                raise LabError(f"item {i}: 'chat' must be a non-empty list of {{role, content}} messages with content")
            d["chat"] = msgs
        d["spans"] = r.get("spans")
        d["group"] = None if r.get("group") is None else str(r["group"])
        d["source"] = None if r.get("source") is None else str(r["source"])
        d["metric"], d["meta"], d["id"] = r.get("metric"), r.get("meta"), r.get("id")
        return d

    def op_dataset_from_contexts(self, name: str, ctxs: list, groups: list | None = None, metric=None, note: str = "",
                                 sources: list | None = None):
        """Make a dataset out of already registered contexts (ctx_add, ctx_positions, other datasets' contexts) without
        copying them: dropping the dataset leaves the contexts alone. groups[i] is item i's bootstrap cluster, default the
        context's meta.source else the context name. sources[i] is item i's source id (the claim checker's independent
        unit; see dataset_add), default groups[i] when groups are given, else the context's meta.source, else the context
        name. metric = the dataset default (spec or registry name; default: each context's own metric). Each item's meta is
        a copy of its context's meta. If a context is dropped later, dataset_eval / the gate raise a LabError naming it and
        dataset_show marks it missing. Returns {"dataset", "n", "n_groups", "n_sources", "contexts": first 5 names}."""
        from .engine import LabError

        if not ctxs:
            raise LabError("ctxs is empty")
        for c in ctxs:
            self._get_ctx(c)
        old = self.datasets.get(name)
        if old is not None and old.get("owned"):
            mine = {it["ctx"] for it in old["items"]} & set(ctxs)
            if mine:
                raise LabError(f"contexts {sorted(mine)[:3]} belong to dataset {name!r} (made by dataset_add); replacing it would drop them. "
                               f"Use another name or dataset_drop it first")
        for k, v in (("groups", groups), ("sources", sources)):
            if v is not None and len(v) != len(ctxs):
                raise LabError(f"{k} has {len(v)} entries for {len(ctxs)} contexts")
        default = None if metric is None else self._ds_check_metric(metric)
        self._ds_drop(name)
        rows = []
        for i, c in enumerate(ctxs):
            cx = self.ctx[c]
            ms = (cx.get("meta") or {}).get("source")
            g = str(groups[i]) if groups is not None else str(ms or c)
            src = str(sources[i]) if sources is not None else g if groups is not None else str(ms or c)
            rows.append({"i": i, "ctx": c, "group": g, "source": src, "meta": _json(cx.get("meta") or {}), "metric": None})
        self.datasets[name] = {"name": name, "note": note, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "n": len(rows), "items": rows,
                               "default_metric": default, "owned": False, "prefix": None}
        return {"dataset": name, "n": len(rows), "n_groups": len({r["group"] for r in rows}), "n_sources": len({r["source"] for r in rows}),
                "contexts": list(ctxs[:5])}

    def op_dataset_show(self, name: str | None = None, item: int | None = None):
        """dataset_show(): the registered datasets (n, note, default metric, whether dataset_drop also drops the contexts).
        dataset_show(name): every item (i, ctx, group, source, len, spans, meta; contexts that no longer exist are marked missing).
        Showing does not count as looking at the items for the claim checker (no forward pass).
        dataset_show(name, item=i): that item plus the decoded text (first 2000 chars) and its resolved metric."""
        from .engine import LabError

        if name is None:
            return {"datasets": {k: {"n": d["n"], "note": d["note"], "default_metric": d["default_metric"] if not isinstance(d["default_metric"], dict)
                                     else self._ds_public(d["default_metric"]), "owned_contexts": d["owned"]} for k, d in self.datasets.items()}}
        ds = self._ds(name)
        rows = []
        for it in ds["items"]:
            c = self.ctx.get(it["ctx"])
            rows.append({"i": it["i"], "ctx": it["ctx"], "group": it["group"], "source": it.get("source"), "meta": it["meta"], **(
                {"missing": True} if c is None else {"len": len(c["ids"]), "spans": c["spans"]})})
        if item is None:
            return {"dataset": name, "n": ds["n"], "note": ds["note"], "items": rows}
        if not 0 <= int(item) < ds["n"]:
            raise LabError(f"item must be in 0..{ds['n'] - 1}")
        it, row = ds["items"][int(item)], rows[int(item)]
        c = self.ctx.get(it["ctx"])
        if c is not None:
            row["text"] = (c.get("text") or self.tok.decode([int(t) for t in c["ids"]]))[:2000]
            try:
                row["metric"] = self._ds_public(self._ds_resolve(ds, it, c, None))
            except LabError as e:
                row["metric_error"] = str(e)
        return {"dataset": name, "item": row}

    def op_dataset_drop(self, name: str):
        """Forget a dataset. For datasets made by dataset_add its contexts (and their activation caches) are dropped as
        well; for dataset_from_contexts the contexts stay. Returns {"dropped", "n", "contexts_dropped"}."""
        self._ds(name)
        r = self._ds_drop(name)
        return {"dropped": name, **r}

    # ------------------------------------------------------------------ evaluation
    def _ds_contrast_plan(self, c: dict, m: dict):
        """Rows to run and what to read for a contrast metric: (rows, lp_pos per row, reads [(row, pos, tok, side, cand_index)]).
        Generalises Engine._readout_plan: when every candidate on both sides is one token, one row (context + suffix) is read
        at its last position for all of them; otherwise one teacher-forced row per candidate (value = sum of its token log-probs)."""
        base = list(c["ids"]) + self._enc(m["suffix"])
        cands = [(side, i, self._enc(x)) for side in ("a", "b") for i, x in enumerate(m[side])]
        if all(len(t) == 1 for _s, _i, t in cands):
            return [base], [[len(base) - 1]], [(0, 0, t[0], side, i) for side, i, t in cands]
        rows = [base + t for _s, _i, t in cands]
        pos = [list(range(len(base) - 1, len(base) - 1 + len(t))) for _s, _i, t in cands]
        reads = [(q, j, tok, side, i) for q, (side, i, t) in enumerate(cands) for j, tok in enumerate(t)]
        return rows, pos, reads

    def _ds_repeat_plan(self, c: dict, m: dict):
        """(p, continuations): the readout position and the token that followed each earlier occurrence of the n-gram that
        ends at p, in order of occurrence (the last entry is the most recent)."""
        from .engine import LabError

        ids = [int(t) for t in c["ids"]]
        pp = self._pos(c, m.get("pos", "decision"))
        if len(pp) != 1:
            raise LabError(f"repeat metric needs a single readout position, pos={m.get('pos')!r} gives {len(pp)}")
        p, n = pp[0], m["n"]
        if p < n - 1:
            raise LabError(f"repeat metric n={n} needs a readout position >= {n - 1}, got {p} (context {c['name']!r})")
        key = ids[p - n + 1: p + 1]
        return p, [ids[q + 1] for q in range(n - 1, p) if ids[q - n + 1: q + 1] == key]

    def _ds_values(self, dataset: str, metric=None, ivs: list | None = None, batch: int = 8):
        """The single evaluation path of dataset_eval and the gate: (values [float | None per item], extra). Single-token
        contrast and repeat items are one row each, batched `batch` rows per forward (right-padded); probes go through
        Engine._eval_metric one by one; an item that needs one row per candidate runs its rows together in their own forward,
        exactly as _eval_metric does (so singleton candidates reproduce it). extra = {"kinds", "top_is_repeat" (per item), "reasons" {i: why None}}."""
        ds = self._ds(dataset)
        items = ds["items"]
        n = len(items)
        vals: list = [None] * n
        extra = {"kinds": [None] * n, "top_is_repeat": [None] * n, "reasons": {}}
        rows, lpp, rivs, want, amax, slots, plans, groups = [], [], [], [], {}, [], {}, []
        for k, it in enumerate(items):
            c = self._ds_ctx(it)
            m = self._ds_resolve(ds, it, c, metric)
            extra["kinds"][k] = m["kind"]
            riv = self._resolve_ivs(c, _subst(ivs, c["name"]) if ivs else ivs)
            if m["kind"] == "probe":
                vals[k] = float(self._eval_metric(c, {"probe": m["probe"], "layer": m["layer"], "pos": m["pos"]}, [riv])[0])
            elif m["kind"] == "contrast":
                rr, pp, reads = self._ds_contrast_plan(c, m)
                r0 = len(rows)
                groups.append((r0, r0 + len(rr)))
                rows += rr
                lpp += pp
                rivs += [riv] * len(rr)
                want += [[] for _ in rr]
                got = []
                for (q, j, tok, side, ci) in reads:
                    want[r0 + q].append((len(slots), j, tok))
                    got.append((len(slots), side, ci))
                    slots.append(None)
                plans[k] = ("contrast", m, got)
            else:
                p, conts = self._ds_repeat_plan(c, m)
                if not conts:
                    extra["reasons"][k] = f"no earlier occurrence of the trailing {m['n']}-gram"
                    continue
                toks = [conts[-1]] if m["mode"] == "last" else sorted(set(conts))
                got = list(range(len(slots), len(slots) + len(toks)))
                groups.append((len(rows), len(rows) + 1))
                want.append([(sl, 0, tok) for sl, tok in zip(got, toks)])
                slots += [None] * len(toks)
                rows.append(list(c["ids"]))
                lpp.append([p])
                rivs.append(riv)
                amax[len(rows) - 1] = (k, conts[-1])
                plans[k] = ("repeat", m, got)
        batch = max(1, int(batch))
        chunks, cur = [], None  # single-row items share a forward; a multi-row item (one row per candidate) gets its own, like _eval_metric
        for a, b in groups:
            if b - a > 1:
                chunks.append((a, b))
                cur = None
            elif cur is not None and b - cur[0] <= batch:
                cur[1] = b
            else:
                cur = [a, b]
                chunks.append(cur)
        for k0, hi in chunks:
            lp, _ = self._forward(rows[k0:hi], rivs[k0:hi], lp_pos=lpp[k0:hi])
            for j, r in enumerate(range(k0, hi)):
                for slot, i, tok in want[r]:
                    slots[slot] = lp[j][i, tok].clone()  # 0-d float32; clone so the [P, V] block can be freed
                if r in amax:
                    kk, last = amax[r]
                    extra["top_is_repeat"][kk] = bool(int(lp[j][0].argmax()) == last)
        for k, (kind, m, got) in plans.items():
            if kind == "contrast":
                if len(m["a"]) == len(m["b"]) == 1:  # one candidate per side: the engine's own float32 arithmetic (exact identity)
                    vals[k] = float(sum((1 if side == "a" else -1) * slots[slot] for slot, side, _ci in got))
                    continue
                sums = {}
                for slot, side, ci in got:
                    sums[(side, ci)] = sums.get((side, ci), 0.0) + float(slots[slot])
                vals[k] = _pool([sums[("a", i)] for i in range(len(m["a"]))], m["pool"]) - _pool([sums[("b", i)] for i in range(len(m["b"]))], m["pool"])
            else:
                vals[k] = _pool([float(slots[s]) for s in got], "max" if len(got) == 1 else "logsumexp")
        return vals, extra

    def op_dataset_eval(self, dataset: str, metric=None, ivs: list | None = None, n_boot: int = 1000, batch: int = 8,
                        per_item_limit: int = PER_ITEM_CAP):
        """Metric value of every item of a dataset (the same ivs on each; the string "{p}" inside an iv is replaced by the
        item's context name), then mean, sd (n-1), 95% cluster-bootstrap CI over the
        items' groups (n_boot resamples, seed 0; null with a single group) and frac_positive, over the items with a value.
        metric: dict spec | registry name | null = each item's metric, else the dataset default, else the
        context's own (see metric_add for the kinds: contrast sets, probe, repeat). Items whose value is undefined (repeat
        without an earlier occurrence) are listed in `skipped` {i: reason} and left out, never counted as 0.
        Returns {"dataset", "metric" (resolved spec, "mixed" when kinds differ), "n", "n_defined", "mean", "sd", "ci95",
        "frac_positive", "n_items" (rows with a value = the full length of per_item), "per_item": [[i, ctx, group, value]]
        (items with a value, in dataset order; ALL of them up to per_item_limit = 5000 rows, 0 = no limit; beyond the limit
        the first per_item_limit rows come back and "per_item_truncated" is true -- the flag is always present; all values are
        in "array", a .npy with NaN for skipped), "skipped", "extra": {repeat: top_is_repeat_frac, n_no_occurrence}, "array"}. Cost: one forward per item for
        single-token contrast / repeat metrics (`batch` rows per forward), one row per candidate otherwise, one per probe item."""
        lim = _limit(per_item_limit)
        vals, extra = self._ds_values(dataset, metric, ivs, batch)
        ds = self._ds(dataset)
        idx = [k for k, v in enumerate(vals) if v is not None]
        x = np.array([vals[k] for k in idx], dtype=float)
        g = [ds["items"][k]["group"] for k in idx]
        out = {"dataset": dataset, "metric": self._ds_metric_summary(ds, metric), "n": ds["n"], "n_defined": len(idx),
               "mean": float(x.mean()) if len(x) else None, "sd": _sd(x) if len(x) else None,
               "ci95": _ci(g, x, n_boot) if len(x) else None, "frac_positive": float((x > 0).mean()) if len(x) else None}
        per = [[k, it["ctx"], it["group"], vals[k]] for k, it in enumerate(ds["items"])]
        rows = [r for r in per if r[3] is not None]
        out["n_items"], out["per_item_truncated"] = len(rows), bool(lim and len(rows) > lim)
        out["per_item"] = rows[:lim] if lim else rows
        out["skipped"] = {str(k): v for k, v in extra["reasons"].items()}
        ex = {}
        if "repeat" in extra["kinds"]:
            tr = [t for t in extra["top_is_repeat"] if t is not None]
            ex = {"top_is_repeat_frac": float(np.mean(tr)) if tr else None, "n_no_occurrence": len(extra["reasons"])}
        out["extra"] = ex
        out["array"] = self._save(np.array([np.nan if v is None else v for v in vals]), f"dataset_{dataset}")
        return out

    # ------------------------------------------------------------------ the generalised gate
    def _ds_fp(self, dataset: str, metric) -> str:
        """Fingerprint of everything a dataset measurement reads besides the weights: per item the token ids, spans,
        position ids, group and resolved metric (probe vectors by value)."""
        ds = self._ds(dataset)
        h = hashlib.sha256()
        for it in ds["items"]:
            c = self._ds_ctx(it)
            h.update(json.dumps([[int(t) for t in c["ids"]], c["spans"], c.get("position_ids"), it["group"],
                                 self._metric_fp(self._ds_resolve(ds, it, c, metric))], default=str, sort_keys=True).encode())
        return h.hexdigest()

    def _ds_control_diffs(self, s: dict, seed: int) -> list[dict]:
        """One same-norm random rank-1 diff per session edit, on the same (param, rows, cols): two unit Gaussian vectors from
        a generator seeded seed * 1000 + edit id, scaled so that ||delta||_F = the edit's fro (edit_apply rank1 u=random
        v=random norm=)."""
        out = []
        for e in s["edits"]:
            nr, nc = e["shape"]
            g = torch.Generator().manual_seed(int(seed) * 1000 + int(e["id"]))
            u, v = torch.randn(nr, generator=g), torch.randn(nc, generator=g)
            out.append({"param": e["param"], "rows": e["rows"], "cols": e["cols"], "alpha": float(e["fro"]), "u": u / u.norm(), "v": v / v.norm()})
        return out

    def _ds_block(self, ds: dict, metric, base: list, edited: list, reasons: dict, n_boot: int, ctl: list | None = None,
                  per_item_limit: int = PER_ITEM_CAP) -> dict:
        """Paired statistics of one dataset: base / edited means and the edited - base deltas with cluster-bootstrap CIs."""
        idx = [k for k in range(ds["n"]) if base[k] is not None and edited[k] is not None]
        g = [ds["items"][k]["group"] for k in idx]
        b, e = np.array([base[k] for k in idx], dtype=float), np.array([edited[k] for k in idx], dtype=float)

        def delta(x):
            d = x - b
            return {"value": float(d.mean()), "ci95": _ci(g, d, n_boot), "sd": _sd(d), "frac_up": float((d > 0).mean()), "d": d}
        dl = delta(e)
        lim = _limit(per_item_limit)
        per = [[k, ds["items"][k]["ctx"], ds["items"][k]["group"], float(b[j]), float(e[j]), float(dl["d"][j])] for j, k in enumerate(idx)]
        out = {"n": ds["n"], "n_defined": len(idx), "metric": self._ds_metric_summary(ds, metric),
               "base": {"mean": float(b.mean()), "ci95": _ci(g, b, n_boot)}, "edited": {"mean": float(e.mean()), "ci95": _ci(g, e, n_boot)},
               "delta": {k: v for k, v in dl.items() if k != "d"}, "skipped": {str(k): v for k, v in reasons.items()},
               "n_items": len(per), "per_item_truncated": bool(lim and len(per) > lim)}
        out["delta"]["per_item"] = per[:lim] if lim else per
        out["array"] = self._save(np.array([[r[3], r[4], r[5]] for r in per]), f"gate_{ds['name']}")
        if ctl is not None:
            c = np.array([ctl[k] for k in idx], dtype=float)
            cd = delta(c)
            out["control"] = {"edited": {"mean": float(c.mean()), "ci95": _ci(g, c, n_boot)}, "delta": {k: v for k, v in cd.items() if k != "d"},
                              "ratio": abs(dl["value"]) / max(abs(cd["value"]), 1e-9)}
            out["control"]["delta"]["per_item"] = [[k, ds["items"][k]["ctx"], ds["items"][k]["group"], float(b[j]), float(c[j]), float(cd["d"][j])]
                                                   for j, k in enumerate(idx)][:lim or None]
        return out

    def op_edit_eval(self, name: str, dataset, metric=None, thresholds: dict | None = None, target_sign: int = 1,
                     control: str | None = None, control_seed: int = 0, also: list | None = None, neutral: bool = True,
                     capability: bool = True, generate: bool = True, gen_tokens: int = 40, n_boot: int = 500,
                     auto: bool = False, fresh_base: bool = False, batch: int = 8, per_item_limit: int = PER_ITEM_CAP):
        """Does this edit move the metric I declared, on data I did not tune it on, only that, and more than a random edit of
        the same size would? The edit gate, for any dataset and readout. Runs the session's edited weights and the base weights
        (swapped in temporarily with the edit gate's _at_base, restored bit-exactly) on every item of each dataset (name or
        list; made with dataset_add / dataset_from_contexts; use data the edit was NOT tuned on) with `metric` (dict spec | registry name | null =
        each item's metric, else the dataset's, else the context's own; see metric_add) and reports, per dataset under "target":
          n, n_defined (items with a value under both weight states; the rest are dropped from the paired statistics and
            listed in `skipped`), metric (the resolved spec; "mixed" when items use different kinds -- pooling values across
            kinds is your choice),
          base and edited: {mean, ci95},
          delta: paired edited - base per item: {value (mean), ci95, sd, frac_up, per_item [[i, ctx, group, base, edited,
            delta]]}; CIs are 95% cluster bootstraps resampling the items' groups (n_boot resamples, seed 0; null with one
            group); per_item holds ALL defined items up to per_item_limit = 5000 rows (0 = no limit), beyond which the first per_item_limit
            come back; "n_items" (the full length) and "per_item_truncated" are always present (the control's per_item is cut alike);
            "array" is the .npy of all [base, edited, delta],
          control (control="random"): the same numbers for a same-norm random edit, plus ratio = |delta.value| /
            max(|control delta.value|, 1e-9) and edits = the control diffs' ||delta||_F. For each session edit a rank-1 diff of
            the SAME Frobenius norm on the same (param, rows, cols) is built from two unit Gaussian vectors seeded
            control_seed * 1000 + edit id (as edit_apply kind=rank1 u=random v=random norm= does), applied on top of the
            base weights, measured, and discarded. Only the gated datasets get a control.
        also: [{"dataset", "metric"}] secondary readouts (e.g. the task metric while gating a repetition metric), reported
        under "also" with base / edited / delta but never gated and without a control.
        Side checks: specificity (token-level KL(base || edited) in nats, mean and max over every position of 8 neutral prose
        texts, 8 unrelated chat prompts with the chat template and 4 text-game agent prompts; KL on neutral text can hide
        damage in an agent format, hence the agent set), capability (40 built-in multiple-choice items: 12 arithmetic, 12
        facts, 8 commonsense, 8 text-game action choices; 4 options each, answer = highest option log-prob; base vs edited
        accuracy, n_lost / n_gained, mean log-prob of the correct option and its margin over the best wrong option),
        generation (greedy gen_tokens on 3 prompts, before / after). Base-side numbers are memoised on the server:
        `base_reused` lists "dataset:<name>", "capability", "generation" reused from earlier gate calls (the
        dataset key hashes each item's token ids, spans, group and resolved metric, probe vectors by value, so changing
        any recomputes); fresh_base=true recomputes. Control and edited rows are never memoised.
        thresholds (declare them before looking): min_target x requires target_sign * delta.value >= x on every gated dataset
        (target_sign +1 = the metric must go up, -1 down); target_ci_excludes_zero: true requires the delta CI to lie on the
        passing side of 0; max_kl x caps the mean KL of each text category; max_capability_drop x caps base - edited accuracy
        (absolute, e.g. 0.05); min_control_ratio x requires control.ratio >= x (needs control="random"). Unknown keys, and
        thresholds whose measurement is switched off, are LabErrors. Without thresholds the verdict is report_only; with them
        verdict = {decision: keep | reject, reasons, checks [{check, value, threshold, pass}], thresholds}. The verdict is
        recorded on the session (last_eval; edit_keep refuses a rejected or stale eval); auto=true rolls back on reject and
        keeps on keep. Every item read counts as looked at for the claim checker (claim_register refuses it as held-out data).
        Refused: no active session / other session name, legacy weights_edit edits active, a dataset with fewer than 2 defined
        items, control other than null | "random", target_sign not +1 / -1.
        Cost: 2 x items forwards per dataset (3 x with control) -- single-token metrics are one row per item -- plus the side
        checks (~70 short forwards + 40 multiple-choice batches + 3 generations; the base side is memoised)."""
        from .engine import LabError

        s = self._edit_sess(name)
        _limit(per_item_limit)
        th = dict(thresholds or {})
        if set(th) - set(GENERIC_THRESHOLD_KEYS):
            raise LabError(f"unknown thresholds {sorted(set(th) - set(GENERIC_THRESHOLD_KEYS))}; known: {GENERIC_THRESHOLD_KEYS}")
        if target_sign not in (1, -1):
            raise LabError("target_sign must be +1 or -1")
        if control not in (None, "random"):
            raise LabError("control must be null or 'random'")
        for k, ok, flag in (("max_kl", neutral, "neutral=true"), ("max_capability_drop", capability, "capability=true"),
                            ("min_control_ratio", control == "random", "control='random'")):
            if k in th and th[k] is not False and not ok:
                raise LabError(f"threshold {k} needs {flag}")
        dss = list(dict.fromkeys([dataset] if isinstance(dataset, str) else list(dataset or [])))
        if not dss:
            raise LabError("dataset is empty")
        extra_sets = []
        for a in also or []:
            if not isinstance(a, dict) or "dataset" not in a:
                raise LabError("also entries must be {'dataset': name, 'metric': spec|name|null}")
            extra_sets.append((a["dataset"], a.get("metric")))
        for d in [*dss, *(d for d, _m in extra_sets)]:
            self._ds(d)
        self._edit_guard()
        t0 = time.time()
        memo = self.__dict__.setdefault("_gate_base", {})
        todo = [(d, metric, True) for d in dss] + [(d, m, False) for d, m in extra_sets]  # (dataset, metric, gated)
        keys = [json.dumps(["ds_rows", d, self._ds_fp(d, m)], default=str) for d, m, _g in todo]
        reused = []
        for (d, _m, _g), k in zip(todo, keys):
            if fresh_base:
                memo.pop(k, None)
            elif k in memo and f"dataset:{d}" not in reused:
                reused.append(f"dataset:{d}")
        ctl = {}
        with self._at_base(s):
            for (d, m, g), k in zip(todo, keys):
                if k not in memo:
                    v, ex = self._ds_values(d, m, None, batch)
                    memo[k] = {"values": v, "extra": ex}
                nd = sum(x is not None for x in memo[k]["values"])
                if nd < 2:
                    raise LabError(f"dataset {d!r} has {nd} defined items under this metric (need >= 2): {memo[k]['extra']['reasons']}")
            side = self._gate_side_base(s, neutral, capability, generate, gen_tokens, fresh_base)
            if control == "random":
                diffs = self._ds_control_diffs(s, control_seed)
                P = self._params()
                for dd in diffs:
                    _apply_diff(P[dd["param"]], dd)
                self.cache.clear()
                for d, m, g in todo:
                    if g:
                        ctl[d] = self._ds_values(d, m, None, batch)[0]  # the session's edited weights come back when _at_base exits
        reused += side["reused"]
        edited = [self._ds_values(d, m, None, batch)[0] for d, m, _g in todo]
        res = {"session": name, "n_edits": len(s["edits"]), "edits": [self._edit_summary(e) for e in s["edits"]], "base_reused": reused}
        blocks = []
        for (d, m, g), k, ed in zip(todo, keys, edited):
            b = self._ds_block(self._ds(d), m, memo[k]["values"], ed, memo[k]["extra"]["reasons"], n_boot, ctl.get(d) if g else None,
                               per_item_limit)
            if g and control == "random":
                b["control"]["edits"] = [float(_delta(dd).norm()) for dd in diffs]
            blocks.append((d, g, b))
        res["target"] = {d: b for d, g, b in blocks if g}
        if extra_sets:
            res["also"] = [{"dataset": d, **b} for d, g, b in blocks if not g]
        res.update(self._gate_side_edited(side, neutral, capability, generate, gen_tokens))
        checks = []
        for d, b in res["target"].items():
            val = target_sign * b["delta"]["value"]
            if "min_target" in th and th["min_target"] is not False:
                checks.append({"check": f"target delta x{target_sign} [{d}]", "value": val, "threshold": th["min_target"],
                               "pass": bool(val >= th["min_target"])})
            if th.get("target_ci_excludes_zero"):
                c = b["delta"]["ci95"]
                checks.append({"check": f"target CI excludes 0 [{d}]", "value": c, "threshold": 0,
                               "pass": bool(c is not None and (c[0] > 0 if target_sign == 1 else c[1] < 0))})
            if "min_control_ratio" in th and th["min_control_ratio"] is not False:
                r = b["control"]["ratio"]
                checks.append({"check": f"control ratio [{d}]", "value": r, "threshold": th["min_control_ratio"], "pass": bool(r >= th["min_control_ratio"])})
        checks += self._gate_side_checks(th, res)
        reasons = [f"{c['check']}: {c['value']} vs {c['threshold']}" + (" (no CI: a single group)" if c["value"] is None else "") for c in checks if not c["pass"]]
        decision = "report_only" if not checks else ("keep" if not reasons else "reject")
        res["verdict"] = {"decision": decision, "reasons": reasons, "checks": checks, "thresholds": th}
        s["last_eval"] = {"n_edits": len(s["edits"]), "verdict": decision, "reasons": reasons, "thresholds": th,
                          "datasets": [*res["target"]]}
        if auto and decision in ("keep", "reject"):
            if decision == "reject":
                res["auto"] = {"action": "rollback", **self.op_edit_rollback(name)}
            else:
                res["auto"] = {"action": "keep", **self.op_edit_keep(name)}
        res["secs"] = round(time.time() - t0, 1)
        return res
