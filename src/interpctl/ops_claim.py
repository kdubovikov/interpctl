"""Claim checker: pre-registered falsifiable predictions tested once on a held-out dataset, plus positive/null controls."""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import re
import time

import numpy as np
import torch

from . import arch

COMPARES = (">=", "<=", "between")
_PLACEHOLDER = re.compile(r"\{([A-Za-z_]\w*)\}")
ITEM_FIELDS = ("ctx", "i", "group", "source")  # fields every dataset item has; meta keys are fields too (these win on a clash)
_FORBIDDEN_OPS = {"null_test", "claim_register", "claim_test", "claims", "controls", "weights_edit", "weights_reset", "note", "journal",
                  "ctx_add", "metric_add", "dataset_add", "dataset_drop", "dataset_from_contexts"}
# ops whose context-name arguments are not "looking" (no model output on the context): see _claim_note_call
_NO_LOOK = {"ctx_add", "ctx_show", "ctx_positions_show", "dataset_add", "dataset_from_contexts", "dataset_show", "dataset_drop",
            "claim_register", "claim_test", "claims", "info", "note", "journal", "metric_add", "metric_show", "precision"}
CONTROLS = ("patch", "random", "induction", "atp")  # not "null": the CLI parses which=null as JSON null
STATE_CONTROL = "state"  # delta / DPLR layers only; asked for by name (and in "all" there), not part of CONTROLS (claim_test's session check)
# the controls' built-in minimal pair: one word differs (red / green), plain text, no chat template, question baked in. It is
# a longer version of the README quickstart's pair: at ~16 tokens some CPU fp32 kernels (the reference chunked delta rule)
# are not bit-reproducible across batch shapes, which the patch control's exact (tolerance 0) identity would flag
CTL_TEXT = ("The box on the kitchen table holds a {} apple and a small brass key. Nothing else is in the box. "
            "Question: is the apple red? Answer:")
CTL_PAIR = (("_ctl_src", CTL_TEXT.format("red")), ("_ctl_dst", CTL_TEXT.format("green")))
CTL_METRIC = {"suffix": "", "a": " yes", "b": " no"}
MIN_SOURCES = 10  # fewest independent sources (clusters) a prediction needs for the verdict 'supported'
CI_METHOD = "95% t interval, item sources as clusters, ratio estimator, G-1 df; ci95_boot = percentile cluster bootstrap (informational)"


def _now() -> tuple[float, str]:
    t = time.time()
    return t, time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


def _hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def ids_sha(ids) -> str:
    """Content key of a context: sha256 of its token ids (a re-added identical text has the same key)."""
    return hashlib.sha256(json.dumps([int(t) for t in ids], separators=(",", ":")).encode()).hexdigest()


def _fill(x, ph: dict):
    """Replace {ctx}-style placeholders in every string of a JSON-like structure (a string that is exactly one
    placeholder keeps the value's type, so '{i}' becomes an int)."""
    if isinstance(x, str):
        m = _PLACEHOLDER.fullmatch(x)
        if m and m.group(1) in ph:
            return ph[m.group(1)]
        return _PLACEHOLDER.sub(lambda mm: str(ph[mm.group(1)]) if mm.group(1) in ph else mm.group(0), x)
    if isinstance(x, list):
        return [_fill(v, ph) for v in x]
    if isinstance(x, dict):
        return {k: _fill(v, ph) for k, v in x.items()}
    return x


def _placeholders(x) -> set:
    if isinstance(x, str):
        return set(_PLACEHOLDER.findall(x))
    if isinstance(x, list):
        return set().union(*map(_placeholders, x)) if x else set()
    if isinstance(x, dict):
        return set().union(*map(_placeholders, x.values())) if x else set()
    return set()


def _path(res, path: str):
    """Follow a dotted path into an op result: dict keys, list indices (ints, negative allowed)."""
    from .engine import LabError

    cur = res
    for k in str(path).split("."):
        try:
            if isinstance(cur, dict):
                cur = cur[k]
            elif isinstance(cur, (list, tuple)):
                cur = cur[int(k)]
            else:
                raise KeyError(k)
        except (KeyError, IndexError, ValueError):
            have = sorted(cur) if isinstance(cur, dict) else (f"list of {len(cur)}" if isinstance(cur, (list, tuple)) else type(cur).__name__)
            raise LabError(f"measure path {path!r}: no {k!r} (at that point: {have})") from None
    return cur


def _fields(it: dict) -> dict:
    """An item's fields for placeholders, `where` filters and pairing: its meta keys plus ctx, i, group, source."""
    meta = it.get("meta") if isinstance(it.get("meta"), dict) else {}
    return {**meta, "ctx": it["ctx"], "i": it["i"], "group": it["group"], "source": str(it.get("source", it["group"]))}


def _cluster_ci(y, g, alpha: float = 0.05):
    """Small-sample CI of the item mean with the sources as clusters: ratio estimator with the cluster-robust variance,
    G/(G-1) * sum_g (y_g - ybar n_g)^2 / N^2, and a t quantile with G-1 degrees of freedom (centred on the item mean;
    equals the ordinary t interval on the source means when sources have equally many items). None with fewer than 2 clusters."""
    from scipy import stats as ss

    y, g = np.asarray(y, float), np.asarray(g)
    uniq = np.unique(g)
    G = len(uniq)
    if G < 2 or not len(y):
        return None
    mean = y.mean()
    r = np.array([(y[g == u] - mean).sum() for u in uniq])
    se = np.sqrt(G / (G - 1) * (r ** 2).sum()) / len(y)
    h = float(ss.t.ppf(1 - alpha / 2, G - 1)) * se
    return [float(mean - h), float(mean + h)]


def _num(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def _check_measure(m, where: str):
    from .engine import LabError

    ok = isinstance(m, str) or (isinstance(m, dict) and (isinstance(m.get("path"), str) or
                                                         (isinstance(m.get("minus"), list) and len(m["minus"]) == 2)))
    if not ok:
        raise LabError(f"{where}: measure is a path string, {{'path': p, 'abs': bool}} or {{'minus': [p, q], 'abs': bool}}; "
                       "'effect': true turns a recovery fraction into a metric change")


def _measure(res, m):
    """The number a measure spec reads from an op result; None when it is missing, null or not finite."""
    if isinstance(m, str):
        return _num(_path(res, m))
    if "path" in m:
        v = _num(_path(res, m["path"]))
    else:
        x, y = (_num(_path(res, q)) for q in m["minus"])
        v = None if x is None or y is None else x - y
    if v is not None and m.get("effect"):  # recovery fraction -> metric change m_patched - m_dst
        s, d = _num(_path(res, "m_src")), _num(_path(res, "m_dst"))
        # atp site=edge `control` holds magnitudes (|x / (m_src - m_dst)|): the sign of the denominator must not flip them
        size = all(str(q).startswith("control.") for q in ([m["path"]] if "path" in m else m["minus"]))
        v = None if s is None or d is None or abs(s - d) <= 1e-6 else v * (abs(s - d) if size else s - d)
    return abs(v) if v is not None and m.get("abs") else v


def _cmp(v: float, compare: str, thr) -> bool:
    return v >= thr if compare == ">=" else v <= thr if compare == "<=" else thr[0] <= v <= thr[1]


def _supports(ci, compare: str, thr):
    """Does the whole CI lie on the passing side of the threshold?"""
    if ci is None:
        return None
    lo, hi = ci
    return bool(lo >= thr if compare == ">=" else hi <= thr if compare == "<=" else thr[0] <= lo and hi <= thr[1])


def _match(f: dict, where: dict | None) -> bool:
    """Item fields f match the filter: every key equal (or, for a list value, one of the list)."""
    for k, w in (where or {}).items():
        v = f.get(k)
        if v != w and not (isinstance(w, list) and v in w):
            return False
    return True


def _pairs(fa: list, fb: list, on: list) -> tuple[list, int]:
    """[(a, partner)] pairing each `where` item with the unique `minus_where` item that agrees on the fields `on`;
    returns the pairs and the number of `where` items without a unique partner."""
    key = lambda f: tuple(json.dumps(f.get(k), sort_keys=True, default=str) for k in on)  # noqa: E731
    bmap = {}
    for f in fb:
        bmap.setdefault(key(f), []).append(f)
    out, n_unpaired = [], 0
    for f in fa:
        p = bmap.get(key(f), [])
        if len(p) != 1:
            n_unpaired += 1
            continue
        out.append((f, p[0]))
    return out, n_unpaired


def induction_scores(A: np.ndarray, period: int) -> np.ndarray:
    """Induction score per head of an attention tensor A [H, T, T] on a sequence made of the same `period` tokens twice:
    mean attention from each second-repeat position i to position i - period + 1 (the token after the earlier copy of
    the current token)."""
    i = np.arange(period, 2 * period)
    return A[:, i, i - period + 1].mean(-1)


def _spearman(a, b) -> float | None:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return None
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


class ClaimOps:
    """Mixin for Engine (see engine.py for helpers: _pos, _forward, _with_ivs, _cached, _eval_metric, ...)."""

    # ------------------------------------------------------------------ state
    def _cs(self) -> dict:
        """Per-server-session state: registered claims, what has been looked at so far ("seen": key -> {label: time}, keys
        src:<item source> and ids:<sha256 of a context's token ids>), control results. Registrations are also written to
        <workdir>/claims/ (and reloaded, hash-checked, when the server restarts)."""
        st = self.__dict__.get("_claim_st")
        if st is None:
            st = self.__dict__["_claim_st"] = {"claims": {}, "seen": {}, "controls": {}, "dir": self.workdir / "claims"}
            st["dir"].mkdir(parents=True, exist_ok=True)
            for f in sorted(st["dir"].glob("*.json")):
                if f.name.endswith(".result.json"):
                    continue
                rec = json.loads(f.read_text())
                ok = "heldout_items" in rec and _hash(self._claim_core(rec)) == rec["hash"]  # records without items predate datasets
                rf = f.with_name(f.stem + ".result.json")
                res = json.loads(rf.read_text()) if rf.exists() else None
                if res is None and f.with_name(f.stem + ".started").exists():  # a test began and left no result: crashed or result deleted
                    res = self._claim_abort(rec, "claim_test started in an earlier session and left no result (crash, or the result file was removed)",
                                            f.with_name(f.stem + ".result.json"))
                st["claims"].setdefault(rec["name"], {})[rec["version"]] = {"rec": rec, "result": res, "hash_ok": ok}
                if res:  # a tested claim's held-out set is spent
                    self._claim_see(self._claim_keys(rec.get("heldout_items") or []), f"claim:{rec['name']}.v{rec['version']}")
        return st

    def _claim_see(self, keys, label: str):
        t = time.time()
        seen = self._cs()["seen"]
        for k in keys:
            seen.setdefault(k, {})[label] = t

    @staticmethod
    def _claim_keys(items: list) -> list:
        """The 'seen' keys of held-out items [{source, ids_sha}]: their sources and their contents."""
        return [f"src:{it['source']}" for it in items] + [f"ids:{it['ids_sha']}" for it in items]

    def _ctx_sha(self, name: str, c: dict) -> str:
        """sha256 of a context's token ids, memoised per context name. The memo holds a reference to the ids list it hashed
        and is reused only for that same list object: keying on id() alone is unsafe, because a re-added context's new list
        can reuse a freed list's id and would get the old content's hash."""
        memo = self.__dict__.setdefault("_ids_sha_memo", {})
        ids = c["ids"]
        hit = memo.get(name)
        if hit is not None and hit[0] is ids and hit[1] == len(ids):
            return hit[2]
        sha = ids_sha(ids)
        memo[name] = (ids, len(ids), sha)
        return sha

    def _claim_label(self) -> str:
        return self.__dict__.get("_claim_reader") or self.__dict__.get("_op_now") or "direct op call"

    def _claim_read_item(self, it: dict, c: dict):
        """A dataset item was read for a computation (DatasetOps._ds_ctx): its source and its content count as seen."""
        self._claim_see([f"src:{it.get('source', it['group'])}", f"ids:{self._ctx_sha(it['ctx'], c)}"], self._claim_label())

    def _claim_note_call(self, op: str, args: dict):
        """Engine.call hook: every registered context named anywhere in an op's arguments counts as seen (by content), except
        for ops that only register, show or drop data (_NO_LOOK). The current op names the reads its dataset items make."""
        self.__dict__["_op_now"] = op
        if op in _NO_LOOK:
            return
        names = set()

        def walk(x):
            if isinstance(x, str):
                if x in self.ctx:
                    names.add(x)
            elif isinstance(x, (list, tuple)):
                for v in x:
                    walk(v)
            elif isinstance(x, dict):
                for v in x.values():
                    walk(v)
        walk(args)
        if names:
            self._claim_see([f"ids:{self._ctx_sha(n, self.ctx[n])}" for n in names], op)

    @staticmethod
    def _claim_abort(rec: dict, why: str, path) -> dict:
        res = {"claim": rec["name"], "version": rec["version"], "hash": rec["hash"], "statement": rec["statement"], "verdict": "aborted",
               "n_pass": 0, "n_pred": len(rec["predictions"]), "tested_at": _now()[1], "registered_at": rec["registered_at"],
               "error": why, "predictions": [], "warnings": [why], "heldout_clean": None}
        path.write_text(json.dumps(res, indent=1))
        return res

    @staticmethod
    def _claim_core(rec: dict) -> dict:
        return {k: rec.get(k) for k in ("name", "version", "statement", "predictions", "heldout", "heldout_items", "heldout_sources")}

    def _claim_get(self, name: str, version: int | None = None) -> dict:
        from .engine import LabError

        vs = self._cs()["claims"].get(name)
        if not vs:
            raise LabError(f"unknown claim {name!r}; have {sorted(self._cs()['claims'])}")
        v = max(vs) if version is None else int(version)
        if v not in vs:
            raise LabError(f"claim {name!r} has versions {sorted(vs)}, not {v}")
        return vs[v]

    def _claim_items(self, dataset) -> list:
        """The held-out dataset's items as the registration locks them: [{i, ctx, source, ids_sha}] (no forward pass)."""
        from .engine import LabError

        if not isinstance(dataset, str):
            raise LabError("heldout must be the name of a registered dataset (dataset_add / dataset_from_contexts)")
        ds = self._ds(dataset)
        out = []
        for it in ds["items"]:
            c = self.ctx.get(it["ctx"])
            if c is None:
                raise LabError(f"held-out dataset {dataset!r}: item {it['i']}'s context {it['ctx']!r} no longer exists")
            out.append({"i": it["i"], "ctx": it["ctx"], "source": str(it.get("source", it["group"])), "ids_sha": self._ctx_sha(it["ctx"], c)})
        if not out:
            raise LabError(f"held-out dataset {dataset!r} is empty")
        return out

    # ------------------------------------------------------------------ validation
    def _claim_default_metric(self, qid: str, op: str, dataset: str):
        """The engine-form metric a prediction without metric= gets when some held-out context has no metric of its own: the
        dataset's default metric (a single-candidate contrast or a probe, resolved to a dict so the registration fixes it);
        a LabError (at registration, before anything is spent) when there is none or it is not usable by the op."""
        from .engine import LabError

        ds = self._ds(dataset)
        bare = [it["ctx"] for it in ds["items"] if not (self.ctx.get(it["ctx"]) or {}).get("metric")]
        if not bare:
            return None
        why = f"prediction {qid}: op {op} reads the context's own metric, but held-out contexts {bare[:3]} have none"
        dm = ds.get("default_metric")
        if dm is None or any(it.get("metric") is not None for it in ds["items"]):
            raise LabError(f"{why} and dataset {dataset!r} has no single default metric (none, or per-item metrics); "
                           f"pass \"metric\": <dict or metric_add name> in the prediction's args")
        sp = self._ds_spec({"name": bare[0]}, dm)
        if sp["kind"] == "contrast" and len(sp["a"]) == len(sp["b"]) == 1:
            return {"suffix": sp["suffix"], "a": sp["a"][0], "b": sp["b"][0]}
        if sp["kind"] == "probe":
            return {"probe": sp["probe"], "layer": sp["layer"], "pos": sp["pos"]}
        raise LabError(f"{why}, and dataset {dataset!r}'s metric ({self._ds_public(sp)}) is not a single readout or a probe that "
                       f"{op} can use; pass \"metric\": <dict or metric_add name> in the prediction's args")

    def _claim_check_prediction(self, i: int, p: dict, fields: list, dataset: str | None = None) -> dict:
        """fields: every held-out item's fields (_fields), for placeholder, filter and pairing checks; dataset: the held-out
        dataset, whose default metric fills a missing metric= (see _claim_default_metric)."""
        from .engine import LabError

        if not isinstance(p, dict):
            raise LabError(f"prediction {i} must be an object")
        miss = [k for k in ("id", "op", "measure", "compare") if k not in p]
        if miss:
            raise LabError(f"prediction {i}: missing {miss}")
        extra = set(p) - {"id", "op", "args", "measure", "compare", "threshold", "thresholds", "aggregate", "where", "minus_where", "pair_on", "null"}
        if extra:
            raise LabError(f"prediction {i}: unknown keys {sorted(extra)}")
        q = {"id": str(p["id"]), "op": str(p["op"]), "args": p.get("args") or {}, "measure": p["measure"], "compare": p["compare"],
             "aggregate": p.get("aggregate", "mean")}
        for k in ("where", "minus_where"):
            if p.get(k) is not None:
                if not isinstance(p[k], dict) or not p[k]:
                    raise LabError(f"prediction {q['id']}: {k} must be a non-empty object of item fields")
                q[k] = p[k]
        thr = p.get("threshold", p.get("thresholds"))
        if q["compare"] not in COMPARES:
            raise LabError(f"prediction {q['id']}: compare must be one of {COMPARES}")
        if q["compare"] == "between":
            if not (isinstance(thr, list) and len(thr) == 2 and thr[0] <= thr[1]):
                raise LabError(f"prediction {q['id']}: 'between' needs threshold [lo, hi]")
            thr = [float(thr[0]), float(thr[1])]
        else:
            if isinstance(thr, bool) or not isinstance(thr, (int, float)):
                raise LabError(f"prediction {q['id']}: {q['compare']} needs a numeric threshold")
            thr = float(thr)
        q["threshold"] = thr
        a = q["aggregate"]
        if not (a in ("mean", "all") or re.fullmatch(r"frac>=(0(\.\d+)?|1(\.0+)?)", str(a))):
            raise LabError(f"prediction {q['id']}: aggregate must be 'mean', 'all' or 'frac>=x' (0<=x<=1)")
        m = q["measure"]
        _check_measure(m, f"prediction {q['id']}")
        if q["op"] in _FORBIDDEN_OPS or not hasattr(self, f"op_{q['op']}"):
            raise LabError(f"prediction {q['id']}: op {q['op']!r} is unknown or not allowed in predictions")
        common = set.intersection(*(set(f) for f in fields))
        every = set.union(*(set(f) for f in fields))
        bad = _placeholders(q["args"]) - common
        if bad:
            raise LabError(f"prediction {q['id']}: placeholders {sorted(bad)} are not fields of every held-out item; "
                           f"available: {sorted(common)}")
        sig = inspect.signature(getattr(self, f"op_{q['op']}"))
        if dataset is not None and "metric" in sig.parameters and "dataset" not in sig.parameters and q["args"].get("metric") is None:
            m = self._claim_default_metric(q["id"], q["op"], dataset)
            if m is not None:
                q["args"] = {**q["args"], "metric": m}
                q["metric_from_dataset"] = True
        try:
            sig.bind(**_fill(q["args"], fields[0]))
        except TypeError as e:
            raise LabError(f"prediction {q['id']}: bad args for op {q['op']}: {e}") from None
        if p.get("null") is not None:
            q["null"] = self._claim_check_null(q, p["null"], [_fill(q["args"], f) for f in fields], dataset)
        for k in ("where", "minus_where"):
            if k in q:
                unk = set(q[k]) - every
                if unk:
                    raise LabError(f"prediction {q['id']}: {k} keys {sorted(unk)} are not item fields; fields: {sorted(every)}")
                if not any(_match(f, q[k]) for f in fields):
                    raise LabError(f"prediction {q['id']}: {k} {q[k]} matches no held-out item")
        if "minus_where" in q:
            named = set(q.get("where") or {}) | set(q["minus_where"])
            on = p.get("pair_on", ["source"])
            if not (isinstance(on, list) and all(isinstance(x, str) for x in on)) or set(on) - every:
                raise LabError(f"prediction {q['id']}: pair_on must be a list of item fields ({sorted(every)})")
            q["pair_on"] = [k for k in on if k not in named]
            prs, _ = _pairs([f for f in fields if _match(f, q.get("where"))], [f for f in fields if _match(f, q["minus_where"])], q["pair_on"])
            if not prs:
                raise LabError(f"prediction {q['id']}: no `where` item has a unique `minus_where` partner agreeing on {q['pair_on']}")
        elif "pair_on" in p:
            raise LabError(f"prediction {q['id']}: pair_on only applies with minus_where")
        return q

    # ------------------------------------------------------------------ registration
    def op_claim_register(self, name: str, statement: str, predictions: list, heldout: str):
        """Pre-register a mechanistic claim: falsifiable predictions plus the held-out DATASET they will be tested on, fixed
        BEFORE any result on that data is seen. Registration is immutable: the stored record carries a sha256 over name,
        version, statement, predictions, the dataset name and every held-out item's context name, source id and token-id
        hash, plus a UTC timestamp; it is written to <workdir>/claims/<name>.v<k>.json. Registering the same name again
        creates version k+1, never an edit. Test it once with claim_test.
        heldout: the name of a registered dataset (dataset_add / dataset_from_contexts) that this server session has NOT
          looked at. Looked at = an op computed on it: any op that reads dataset items (dataset_eval, edit_eval, dir_optimize,
          lens_fit, ...) marks each item's source id and content; any op called through the server/CLI with a context's name
          anywhere in its arguments (run, patch_sweep, ...) marks that context's content (token ids). Registering, showing
          (dataset_show, ctx_show) and dropping do not count. Registration is refused if any held-out item's source or content
          was seen in this session, or belongs to a tested (or aborted) claim's held-out set. Build the held-out data
          fresh (other documents / template instances than the ones you explored) and register before evaluating it.
          Reads before this server started are not known to the checker.
          Each item's `source` (dataset_add "source", default its group, else "<dataset>/<i>"; see dataset_add and
          dataset_from_contexts) is its independent unit: the cluster of every confidence interval and the unit of
          "unseen". Items from the same document / template instance must share a source. Use at least 10 distinct
          sources: with fewer, claim_test cannot return 'supported'.
        predictions: list of {id, op, args, measure, compare, threshold, aggregate[, where, minus_where, pair_on]}:
          op/args: any lab op (not null_test / claim_* / controls / ctx_add / metric_add / dataset_add / dataset_drop / dataset_from_contexts
            / weights_edit / weights_reset / note / journal), run once per held-out item. In string values, {ctx} (the
            item's context name), {i} (its index), {group}, {source} and {<meta key>} (any key of the item's meta that every
            held-out item has, e.g. dataset_add items with "meta": {"pair": "c3", "corrupt": "c3_b"}) are replaced per item,
            e.g. {"src": "{ctx}", "dst": "{corrupt}", "heads": [[17, 1]]}; a string that is exactly one placeholder keeps the
            value's type ("{i}" is an int). Placeholders and argument names are checked against the items and the op's
            signature at registration, so typos fail now, not at test time. Ops read a context's OWN metric unless given
            metric=, and contexts made by dataset_add carry none (the dataset's metric lives on the dataset). So when an
            op takes `metric` (and no `dataset`: dataset ops resolve the dataset's metric themselves), args has none and any held-out context lacks one, registration fills args.metric with the
            held-out dataset's default metric, resolved to a dict (a single-candidate contrast or a probe; a metric_add
            name is resolved now), stores it in the hashed registration (the prediction is marked metric_from_dataset),
            and so fixes it before the test; when the dataset has no such metric (none, per-item metrics, a candidate
            set or a repeat metric) registration is refused and asks for "metric" in args.
          measure: dotted path into the op result ("metric", "per_head.0.2", lists indexed by int), or {"path": p, "abs": true},
            or {"minus": [p, q], "abs": true} (value = result[p] - result[q], e.g. "metric_intervened" minus "metric" for a
            run with ivs). Values that are null/nan count as missing. A path that does not exist in the op's result is only
            found at test time and SPENDS the claim (verdict 'aborted'): check the paths with the op on non-held-out data
            first. head_sweep rounds per_head to 3 decimals (<= 5e-4 per item).
          compare: ">=" | "<=" | "between" (threshold [lo, hi]); threshold: number.
          aggregate: "mean" (the mean over items is compared; t interval over sources), "all" (every item must pass),
            "frac>=x" (at least the fraction x of items pass the per-item comparison; interval over sources).
          where / minus_where (optional item filters on item fields: ctx, i, group, source and meta keys, e.g.
            {"condition": "swap"}; a list value matches any of its elements): with `where` only the matching items are used;
            with `minus_where` as well the value is measure(item in where) - measure(partner in minus_where), the partner
            being the unique minus_where item that agrees on the fields `pair_on` (default ["source"]; fields named in either
            filter are left out). Filter keys must be item fields and each filter must match at least one item, and a
            contrast at least one pair (checked at registration on metadata only).
          null (optional): {} or {"draws": 19, "alpha": 0.05, "seed": 0, "refit": [...], "kind": "init"}: the prediction passes only
            if it meets its threshold AND the same aggregate, computed on `draws` untrained copies of the model, reaches the
            observed value rarely enough (p <= alpha; one-sided, in the direction of compare). Needs compare ">=" or "<=",
            aggregate "mean" and an op null_test accepts; recovery fractions need "effect": true in measure (then the threshold is
            in metric units). A direction the args use must be made by a `refit` step, on data that is not held out: the
            prediction is then evaluated with the refitted direction, on the loaded model and on every draw. A head or layer
            you chose by exploring the loaded model is a search the draws do not repeat, also on fresh prompts, so p is then too
            small. See null_test for what this does and does not show. Costs (draws + 1) x the prediction.
        Returns {name, version, hash, registered_at, dataset, n_items, n_heldout_sources, predictions: ids, warnings}.
        Cost: none (no forward pass).
        Example (CLI): interpctl claim_register name=late_heads statement="heads 3.1 and 3.2 carry the answer" heldout=fresh
          predictions='[{"id": "recov", "op": "head_sweep", "args": {"src": "{ctx}", "dst": "{corrupt}", "heads": [[3, 1], [3, 2]],
          "together": true}, "measure": "per_head.0.2", "compare": ">=", "threshold": 0.5}]'"""
        from .engine import LabError

        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", name):
            raise LabError("claim name must match [A-Za-z0-9_-]{1,48}")
        if not isinstance(statement, str) or not statement.strip():
            raise LabError("statement must be a non-empty string")
        if not isinstance(predictions, list) or not predictions:
            raise LabError("predictions must be a non-empty list")
        items = self._claim_items(heldout)
        fields = [_fields(it) for it in self._ds(heldout)["items"]]
        preds = [self._claim_check_prediction(i, p, fields, heldout) for i, p in enumerate(predictions)]
        if len({p["id"] for p in preds}) != len(preds):
            raise LabError("prediction ids must be unique")
        st = self._cs()
        seen = {}
        for it in items:
            for k in self._claim_keys([it]):
                if k in st["seen"]:
                    seen.setdefault(it["ctx"], {}).update({k.split(":")[0]: sorted(st["seen"][k])})
        if seen:
            ex = list(seen.items())[:3]
            raise LabError(f"held-out is not unseen: {len(seen)} of {len(items)} items of dataset {heldout!r} were already looked at in "
                           f"this session (by source id or by content) (e.g. {ex}); build fresh held-out data and register before evaluating it")
        version = max(st["claims"].get(name, {0}) or {0}) + 1
        srcs = sorted({it["source"] for it in items})
        t, iso = _now()
        rec = {"name": name, "version": version, "statement": statement, "predictions": preds, "heldout": heldout,
               "heldout_items": [{k: it[k] for k in ("ctx", "source", "ids_sha")} for it in items], "heldout_sources": srcs}
        rec["hash"] = _hash(self._claim_core(rec))
        rec.update({"registered_at": iso, "registered_epoch": t, "model": self.model_name, "dtype": self.dtype,
                    "weight_edits": sorted(self.orig_weights)})
        (st["dir"] / f"{name}.v{version}.json").write_text(json.dumps(rec, indent=1))
        st["claims"].setdefault(name, {})[version] = {"rec": rec, "result": None, "hash_ok": True}
        nk = len(srcs)
        return {"name": name, "version": version, "hash": rec["hash"], "registered_at": iso, "dataset": heldout, "n_items": len(items),
                "n_heldout_sources": nk, "predictions": [p["id"] for p in preds], "status": "registered",
                "warnings": [f"only {nk} independent sources < {MIN_SOURCES}: claim_test cannot give 'supported', at best 'partially'"]
                if nk < MIN_SOURCES else [],
                "note": f"immutable; do not evaluate dataset {heldout!r} before claim_test(name) scores it (a late look is reported as heldout_clean=false)"}

    # ------------------------------------------------------------------ testing
    def _claim_run_pred(self, p: dict, items: list, n_boot: int, cache: dict) -> dict:
        """items: the held-out dataset's items; cache: {(op, args json, item i): result} shared by the predictions."""
        from ._util import cluster_bootstrap

        fs = [_fields(it) for it in items]
        measure, fn = p["measure"], getattr(self, f"op_{p['op']}")
        f0, t0 = self.n_forward, time.time()

        def value(f):
            args = _fill(p["args"], f)
            k = (p["op"], json.dumps(args, sort_keys=True, default=str), f["i"])
            if k not in cache:
                cache[k] = fn(**copy.deepcopy(args))
            return _measure(cache[k], measure)
        a = [f for f in fs if _match(f, p.get("where"))]
        rows, groups, n_unpaired = [], [], 0
        if p.get("minus_where") is None:
            for f in a:
                rows.append((f["ctx"], value(f)))
                groups.append(f["source"])
        else:
            prs, n_unpaired = _pairs(a, [f for f in fs if _match(f, p["minus_where"])], p.get("pair_on", ["source"]))
            for fa, fb in prs:
                va, vb = value(fa), value(fb)
                rows.append((f"{fa['ctx']}-{fb['ctx']}", None if va is None or vb is None else va - vb))
                groups.append(fa["source"])
        vals = np.array([np.nan if v is None else v for _, v in rows], float)
        ok_item = np.array([bool(np.isfinite(v) and _cmp(v, p["compare"], p["threshold"])) for v in vals], bool)
        fin = np.isfinite(vals)
        g = np.array(groups)
        n, n_missing = len(vals), int((~fin).sum())
        agg, cmp_, thr = p["aggregate"], p["compare"], p["threshold"]
        ci = ci_boot = None
        if agg == "mean":
            value_ = float(vals[fin].mean()) if fin.any() else None
            passed = value_ is not None and _cmp(value_, cmp_, thr)
            if fin.sum() and len(set(g[fin])) > 1:
                gg, xx = g[fin], vals[fin]
                ci, ci_boot = _cluster_ci(xx, gg), cluster_bootstrap(gg, lambda i: float(xx[i].mean()), n_boot)
            sup = _supports(ci, cmp_, thr) if passed else (False if value_ is not None else None)
        else:
            frac = float(ok_item.mean()) if n else None  # missing items count as failures
            value_ = frac
            if agg == "all":
                passed, sup = bool(n and ok_item.all()), bool(n and ok_item.all())
            else:
                q = float(agg[len("frac>="):])
                passed = frac is not None and frac >= q
                if n and len(set(g)) > 1:
                    ci, ci_boot = _cluster_ci(ok_item.astype(float), g), cluster_bootstrap(g, lambda i: float(ok_item[i].mean()), n_boot)
                sup = (None if ci is None else bool(ci[0] >= q)) if passed else False
        out = {"id": p["id"], "op": p["op"], "measure": measure, "compare": cmp_, "threshold": thr, "aggregate": agg,
               "n": n, "n_missing": n_missing, "n_unpaired": n_unpaired, "n_sources": len(set(groups)),
               "value": value_, "ci95": ci, "ci95_boot": ci_boot, "passed": bool(passed), "ci_supports": sup,
               "forwards": self.n_forward - f0, "secs": round(time.time() - t0, 1),
               "rows": [[k, None if not np.isfinite(v) else float(v)] for (k, _), v in zip(rows, vals)]}
        if agg != "mean":
            out["n_item_pass"] = int(ok_item.sum())
        return out

    def op_claim_test(self, name: str, version: int | None = None, n_boot: int = 1000):
        """Test a registered claim ONCE on its held-out dataset: run every prediction's op on every (matching) item,
        aggregate, and store the result next to the registration (<workdir>/claims/<name>.v<k>.result.json). A tested claim
        cannot be tested again or edited: register a new version (on fresh held-out data: the tested set is spent).
        The dataset must be registered in this server (after a restart, re-add the same items under the same name; the
        registration's per-item context names, sources and token-id hashes must match exactly, otherwise the test is refused
        before anything runs and the claim stays untested).
        Per prediction: value (the aggregate), ci95 (95% t interval with the item SOURCES as clusters: ratio estimator with a
        cluster-robust variance, G-1 degrees of freedom; null with a single source or for aggregate 'all'; ci95_boot is the
        percentile cluster bootstrap, informational and too narrow with ~10 sources), passed (the aggregate satisfies
        compare/threshold on the point estimate), ci_supports (the WHOLE ci95 is on the passing side; null without an
        interval), n_sources (clusters used), n / n_missing (items with a null/nan measure; under 'all' and 'frac' they count
        as failures, under 'mean' they are dropped), n_unpaired (minus_where items without a unique partner, dropped) and
        per-item rows (in the stored result file). A prediction registered with `null` also has threshold_passed and null {p,
        beats_null, null mean / sd / min / max, excess, ...}; its passed needs both.
        verdict: 'supported' = every prediction passed, every ci_supports is true, and every prediction rests on at least 10
        independent sources (a single source, or any prediction without an interval, can never support a claim); 'partially' =
        some passed, or all passed but a CI crosses a threshold / too few sources (see verdict_notes: the data fit but cannot
        exclude failure); 'not supported' = none passed; 'aborted' = the test failed midway (bad measure path, op error): the
        held-out set is spent and the claim is final, it stores no predictions.
        Refuses if the hash no longer matches, if the claim was tested, or if the dataset's items differ from the registered
        ones. Also reports, as warnings (the verdict is still given): `controls` not passed in this server session (run
        `controls` first; claims are only as trustworthy as the ops), weight edits that differ from when the controls ran,
        and `heldout_clean`=false when any op looked at a held-out item's source or content after registration (the test's
        own reads are recorded under its own label). A crash midway leaves a `.started` marker next to the registration: on
        restart the claim counts as aborted.
        Cost: the predictions' ops times the number of items (e.g. a one-head head_sweep is ~0.2 s per item); identical op
        calls are run once and shared between predictions."""
        from .engine import LabError

        st = self._cs()
        e = self._claim_get(name, version)
        rec = e["rec"]
        if not e["hash_ok"] or _hash(self._claim_core(rec)) != rec["hash"]:
            raise LabError("registration hash mismatch (or a record from an older format): the stored claim was modified; register a new version")
        if e["result"] is not None:
            raise LabError(f"{name} v{rec['version']} was already tested (verdict {e['result']['verdict']}); a tested claim is final, "
                           "register a new version to test a revised claim")
        now = [{k: it[k] for k in ("ctx", "source", "ids_sha")} for it in self._claim_items(rec["heldout"])]
        if now != rec["heldout_items"]:
            nd = sum(a != b for a, b in zip(now, rec["heldout_items"])) + abs(len(now) - len(rec["heldout_items"]))
            raise LabError(f"dataset {rec['heldout']!r} differs from the registered held-out set ({nd} items differ in context name, "
                           f"source or tokens; {len(now)} vs {len(rec['heldout_items'])} items): re-add exactly the registered items; "
                           f"the claim was not tested")
        if any("null" in p for p in rec["predictions"]):
            self._null_supported()  # refuse now (e.g. too little host memory), not after the held-out set is spent
            for p in rec["predictions"]:
                self._null_check_heldout(f"prediction {p['id']}: null", p.get("null", {}).get("refit", []), rec["heldout"])
        label = f"claimtest:{name}.v{rec['version']}"  # the test's own reads; any other label touching the items is a late look
        warnings = []
        ctl = st["controls"]
        missing = [c for c in CONTROLS if c not in ctl]
        failed = [c for c, r in ctl.items() if not r["passed"]]
        if missing or failed:
            warnings.append(f"controls not passed in this server session (missing: {missing}, failed: {failed}); run `controls` first")
        elif any(r["weight_edits"] != sorted(self.orig_weights) for r in ctl.values()):
            warnings.append("weight edits differ from those active when the controls ran; re-run `controls`")
        if self.orig_weights:
            warnings.append(f"weight edits are active during this test: {sorted(self.orig_weights)}")
        stem = st["dir"] / f"{name}.v{rec['version']}"
        # from here the held-out set is spent: the marker survives a crash, and any failure below stores an 'aborted' result
        stem.with_name(stem.name + ".started").write_text(_now()[1])
        try:
            res = self._claim_test_run(rec, label, warnings, int(n_boot))
        except Exception as ex:
            e["result"] = self._claim_abort(rec, f"{type(ex).__name__}: {ex}", stem.with_name(stem.name + ".result.json"))
            self._claim_see(self._claim_keys(rec["heldout_items"]), f"claim:{name}.v{rec['version']}")
            raise LabError(f"claim_test aborted ({type(ex).__name__}: {ex}); the held-out set is spent and {name} v{rec['version']} is final "
                           "(verdict 'aborted'): register a new version on fresh held-out data") from ex
        (st["dir"] / f"{name}.v{rec['version']}.result.json").write_text(json.dumps(res, indent=1))
        e["result"] = res
        self._claim_see(self._claim_keys(rec["heldout_items"]), f"claim:{name}.v{rec['version']}")
        return {**res, "predictions": [{k: v for k, v in r.items() if k != "rows"} for r in res["predictions"]],
                "rows": "per-item rows are in the stored result file", "result_path": str(st["dir"] / f"{name}.v{rec['version']}.result.json")}

    def _claim_test_run(self, rec: dict, label: str, warnings: list, n_boot: int) -> dict:
        st = self._cs()
        ctl = st["controls"]
        keys = {it["ctx"]: self._claim_keys([it]) for it in rec["heldout_items"]}
        late = {}
        for c, ks in keys.items():
            got = sorted({lab for k in ks for lab, t in st["seen"].get(k, {}).items() if lab != label and t > rec["registered_epoch"]})
            if got:
                late[c] = got
        if late:
            warnings.append(f"heldout_clean=false: {len(late)} held-out items were looked at after registration "
                            f"(e.g. {list(late.items())[:2]})")
        items = self._ds(rec["heldout"])["items"]
        old = self.__dict__.get("_claim_reader")
        self.__dict__["_claim_reader"] = label
        self._claim_see([k for ks in keys.values() for k in ks], label)
        preds, notes, cache = [], [], {}
        try:
            for p in rec["predictions"]:
                r = self._claim_run_null(p, items, n_boot) if "null" in p else self._claim_run_pred(p, items, n_boot, cache)
                if "null" in p and r["threshold_passed"] and not r["passed"]:
                    notes.append(f"{p['id']}: the threshold is met but untrained copies of the model do too (p = {r['null'].get('p')})")
                if r["n_missing"]:
                    warnings.append(f"{p['id']}: {r['n_missing']} of {r['n']} items had a missing measure")
                if r["n_unpaired"]:
                    warnings.append(f"{p['id']}: {r['n_unpaired']} items had no unique partner in minus_where and were dropped")
                if r["n_sources"] < 2 and r["aggregate"] != "all":
                    warnings.append(f"{p['id']}: fewer than 2 sources, no confidence interval")
                if r["passed"] and r["n_sources"] < MIN_SOURCES:
                    notes.append(f"{p['id']}: passed with only {r['n_sources']} independent sources (< {MIN_SOURCES})")
                if r["passed"] and r["ci_supports"] is not True:
                    notes.append(f"{p['id']}: passed on the point estimate but the 95% interval {r['ci95']} " +
                                 ("is not on the passing side of the threshold" if r["ci_supports"] is False else "does not exist"))
                preds.append(r)
        finally:
            if old is None:
                self.__dict__.pop("_claim_reader", None)
            else:
                self.__dict__["_claim_reader"] = old
        npass = sum(r["passed"] for r in preds)
        if npass == len(preds) and not notes:
            verdict = "supported"
        elif npass:
            verdict = "partially"
        else:
            verdict = "not supported"
        t, iso = _now()
        return {"claim": rec["name"], "version": rec["version"], "hash": rec["hash"], "statement": rec["statement"], "verdict": verdict,
                "verdict_notes": notes, "n_pass": npass, "n_pred": len(preds), "tested_at": iso, "registered_at": rec["registered_at"],
                "dataset": rec["heldout"], "n_items": len(items), "n_sources": len(rec["heldout_sources"]), "heldout_clean": not late,
                "warnings": warnings, "ci_method": CI_METHOD, "min_sources": MIN_SOURCES,
                "controls": {c: r["passed"] for c, r in ctl.items()}, "weight_edits": sorted(self.orig_weights), "predictions": preds}

    def op_claims(self, name: str | None = None, version: int | None = None):
        """No name: every registered claim (all versions): status (registered | tested), verdict, hash prefix, registration
        and test time, held-out dataset summary, prediction ids, and whether the controls have passed in this session.
        name (+ version, default latest): the full registration and, once tested, the full result (rows included)."""
        st = self._cs()
        ctl = {c: st["controls"][c]["passed"] if c in st["controls"] else None for c in CONTROLS}
        if name is not None:
            e = self._claim_get(name, version)
            return copy.deepcopy({"registration": e["rec"], "result": e["result"], "hash_ok": e["hash_ok"], "controls": ctl})
        rows = []
        for n, vs in sorted(st["claims"].items()):
            for v, e in sorted(vs.items()):
                r, rec = e["result"], e["rec"]
                h = (f"dataset {rec['heldout']}: {len(rec['heldout_items'])} items, {len(rec['heldout_sources'])} sources"
                     if isinstance(rec.get("heldout"), str) and rec.get("heldout_items") is not None else "older record format (not testable)")
                rows.append({"name": n, "version": v, "status": "tested" if r else "registered", "verdict": r and r["verdict"],
                             "passes": r and f"{r['n_pass']}/{r['n_pred']}", "hash": rec["hash"][:12], "hash_ok": e["hash_ok"],
                             "registered_at": rec["registered_at"], "tested_at": r and r["tested_at"], "heldout": h,
                             "predictions": [p["id"] for p in rec["predictions"]], "statement": rec["statement"]})
        return {"claims": rows, "controls": ctl,
                "controls_ok": all(v for v in ctl.values())}

    # ------------------------------------------------------------------ controls
    def _ctl_ctx(self):
        """The built-in control pair (CTL_PAIR: one word differs, question baked in, readout ' yes' vs ' no'), rebuilt per call."""
        from .engine import LabError

        for n, text in CTL_PAIR:
            self.op_ctx_add(n, text=text, metric=dict(CTL_METRIC))
        (a, _), (b, _) = CTL_PAIR
        ia, ib = self.ctx[a]["ids"], self.ctx[b]["ids"]
        if len(ia) != len(ib) or ia == ib or not self._enc(CTL_METRIC["a"]) or not self._enc(CTL_METRIC["b"]):
            raise LabError(f"this tokenizer does not give the built-in control pair as two different equal-length contexts with a ' yes' / ' no' "
                           f"readout ({len(ia)} vs {len(ib)} tokens): pass src= and dst= (two equal-length contexts with a metric)")
        return a, b

    @property
    def _tol(self) -> float:
        return 1e-3 if self.dtype == "float32" else 0.1

    def _ctl_pair(self, src: str | None, dst: str | None):
        """(src, dst) context names of a control: the built-in pair (CTL_PAIR: '... a red apple ...' / '... a green
        apple ...') by default; with src= / dst= two of the caller's contexts (equal length, each with a metric: baked,
        empty suffix)."""
        from .engine import LabError

        if (src is None) != (dst is None):
            raise LabError("pass both src= and dst= (two equal-length contexts with a metric) or neither (the built-in pair)")
        if src is None:
            return self._ctl_ctx()
        cs, cd = self._get_ctx(src), self._get_ctx(dst)
        if len(cs["ids"]) != len(cd["ids"]):
            raise LabError(f"src ({len(cs['ids'])} tokens) and dst ({len(cd['ids'])} tokens) must have the same length")
        for c in (cs, cd):
            if not c.get("metric"):
                raise LabError(f"context {c['name']!r} has no metric (ctx_add metric=...)")
        return src, dst

    def _control_patch(self, src: str | None = None, dst: str | None = None):
        """src==dst patches change nothing (any site and layer, all positions; recurrent layers also kernel q / o overrides with
        the layer's own values and an empty state removal); a complete patch (layer 0, all positions, question baked in so there
        is no unpatched suffix) reproduces the source's metric. RWKV-7 also reports the full patch without v_first."""
        a, b = self._ctl_pair(src, dst)
        c = self._get_ctx(a)
        m = self._metric(c, None)
        f32 = self.dtype == "float32"
        tol_id = (0.0 if self.device == "cpu" else 1e-4) if f32 else 0.1  # same batch: exact in fp32 on CPU; GPU kernels / large models sit at 1e-5..1e-4
        tol_full = (1e-5 if self.device == "cpu" else 1e-4) if f32 else 0.1
        worst, rows = 0.0, []
        Ls = sorted({0, self.L // 2, self.L - 1})
        ivs = [(site, l, {"kind": "patch", "site": site, "layer": l, "pos": "all", "src": a,
                                                      **({"head": 0} if site == "head" else {})})
               for site in ("resid", "attn", "mlp", "head") if site != "mlp" or self.arch.mlp[0] is not None for l in Ls]
        ivs += [(f"kernel_{arg}", l, {"kind": "kernel", "arg": arg, "layer": l, "pos": "all", "src": a})
                for l in Ls if self.arch.kind[l] in ("delta", "dplr") for arg in ("q", "o")]
        ivs += [("state_empty", l, {"kind": "state", "layer": l, "entries": []}) for l in Ls if self.arch.kind[l] in ("delta", "dplr")]
        for site, l, iv in ivs:
            clean, pat = self._eval_metric(c, m, [[], self._resolve_ivs(c, [iv])])
            d = abs(pat - clean)
            worst = max(worst, d)
            rows.append([site, l, d])
        full = []
        for s_, d_ in ((a, b), (b, a)):
            cd = self._get_ctx(d_)
            iv = {"kind": "patch", "site": "resid", "layer": 0, "pos": "all", "src": s_}
            riv = self._resolve_ivs(cd, [iv])
            m_dst, m_pat = self._eval_metric(cd, m, [[], riv])
            m_src = self._eval_metric(self._get_ctx(s_), m, [[]])[0]
            f = {"src": s_, "dst": d_, "m_src": m_src, "m_dst": m_dst, "m_patched": m_pat, "abs_err": abs(m_pat - m_src),
                 "recovery": (m_pat - m_dst) / (m_src - m_dst) if abs(m_src - m_dst) > 0.05 else None}
            if self.arch.flags.vfirst:  # RWKV-7: the second stream; without it the patch is not complete (the channel is real)
                nv = [{k: v for k, v in r.items() if k != "vf"} for r in riv]
                f["abs_err_without_vfirst"] = abs(self._eval_metric(cd, m, [nv])[0] - m_src)
                f["vfirst_channel_real"] = bool(f["abs_err_without_vfirst"] > 1e-3)
            full.append(f)
        err = max(f["abs_err"] for f in full)
        return {"passed": bool(worst <= tol_id and err <= tol_full), "tol": tol_id, "tol_full": tol_full, "identity_max_abs_change": worst,
                "full_patch_max_abs_error": err, "full_patch": full, "identity_rows_cols": ["site", "layer", "abs_change"],
                "identity_rows": rows, "pair": f"{a} -> {b}",
                "criteria": f"src==dst (resid / attn / mlp / head, kernel q / o and empty state removal on recurrent layers; same batch): "
                            f"|change| <= {tol_id} (0 on CPU fp32, 1e-4 on GPU fp32); layer-0 all-position patch: |m_patched - m_src| <= {tol_full}"}

    def _control_state(self, src: str | None = None, dst: str | None = None):
        """Exactness of the state-level ops on delta / DPLR layers (spec section 6): implicit-attention reconstruction, the c2
        removal identity, propagated == post-pair removal, E == the effective-key sum, conv_tap(None) == the captured argument and
        prefix reuse == whole rows for head_sweep / kernel_sweep / state_sweep. Entries are the three tokens 5..3 before the
        readout position t of dst (a baked context)."""
        from .engine import LabError
        rec = [l for l, k in enumerate(self.arch.kind) if k in ("delta", "dplr")]
        if not rec:
            raise LabError(arch.refusal(self.arch, "controls state", "kernel", None, "controls patch / random / atp"))
        soft = [l for l in range(self.L) if l not in rec and self._kvsoft(l)]  # a hybrid's softmax layers: key-mask identity
        s_, d_ = self._ctl_pair(src, dst)
        c = self._get_ctx(d_)
        m = self._metric(c, None)
        ids, T = c["ids"], len(c["ids"])
        rows, pos, _ = self._readout_plan(c, m)
        if rows[0] != ids or "probe" in m:
            raise LabError("controls state needs a baked context with a readout metric (empty suffix, no probe)")
        t = pos[0][0]
        if t < 6:
            raise LabError(f"controls state needs a context of at least 7 tokens, got {T}")
        J = [t - 5, t - 4, t - 3]
        P = J[-1] + 1
        k = 1.0 if self.dtype == "float32" else 1e3  # tolerances below are fp32's; looser otherwise
        kg = k * (10.0 if self.dtype == "float32" and self.device != "cpu" else 1.0)  # fp32 on GPU (Triton tf32 floor, 2.7B-4B models) measured 1e-5..5e-5
        siv = lambda l, **kw: {"kind": "state", "layer": l, "entries": J, **kw}  # noqa: E731
        res = {l: {"kind": self.arch.kind[l]} for l in rec + soft}
        allp = [list(range(T))]
        for l in soft:  # masking J from the queries >= P renormalises the read: o'_t = (o_t - sum_J p v) / (1 - sum_J p)
            _, got = self._forward([ids], [[]], capture={"k:o": [l], "k:p": [l], "k:v": [l]}, lp_pos=[[]])
            _, ed = self._forward([ids], [self._resolve_ivs(c, [siv(l, at=P)])], capture={"k:o": [l]}, lp_pos=[[]])
            p, v, o = got["k:p"][l][0][:, t], got["k:v"][l][0], got["k:o"][l][0, t]  # [H, T], [T, KV, dv], [H, dv]
            vh = v.repeat_interleave(p.shape[0] // v.shape[1], 1).transpose(0, 1)  # [H, T, dv]
            pj = p[:, J]
            pred = (o - torch.einsum("hj,hjv->hv", pj, vh[:, J])) / (1 - pj.sum(-1, keepdim=True))
            res[l]["keymask_rel_err"] = float((ed["k:o"][l][0, t] - pred).norm() / (pred.norm() + 1e-30))
            res[l]["keymask_removed_p"] = float(pj.sum(-1).mean())
        for l in rec:
            r = res[l]
            r["recon_rel_err"] = float(self.op_state_attn(d_, l, "all", query=[t])["totals"]["recon_rel_err"])  # (i)
            r["c2_rel_err"] = self._do_t_check(c, m, l, [siv(l)], "remove")  # (ii)
            lp = self._forward([ids] * 2, [self._resolve_ivs(c, [siv(l)]), self._resolve_ivs(c, [siv(l, at=P)])], lp_pos=allp * 2)[0]
            r["subprop_vs_sub_maxabs"] = float((lp[0] - lp[1]).abs().max())  # (iii)
            cap = self._state_capture(ids, [l])[0][l]  # (iv): E (zero-start replay) against k~_j(P-1) carried by explicit transitions
            cn = self._canon_layer(l, cap)
            _, _, v, dd, u, w = cn
            kt = {j: cn[1][0, :, j] for j in J}
            for i in range(J[0] + 1, P):
                for j in J:
                    if j < i:
                        kt[j] = dd[0, :, i] * kt[j] + u[0, :, i] * (kt[j] * w[0, :, i]).sum(-1, keepdim=True)
            ref = sum(kt[j][..., None] * v[0, :, j, None, :] for j in J)
            r["E_vs_effective_keys_rel_err"] = float((self._entries_E(cn, 0, J, P)[0] - ref).norm() / (ref.norm() + 1e-30))
            r["conv_tap_none_arg_rel_err"], r["conv_tap_none_logit_rel"] = None, None  # (v)
            try:
                x, pp = cap["x"].to(self.device, self.hf.dtype), torch.arange(T, device=self.device)[None]
                r["conv_tap_none_arg_rel_err"] = max(
                    float((self._conv_arg(l, g, None, x, pp)[0].cpu() - cap[g][0]).norm() / (cap[g][0].norm() + 1e-30))
                    for g in (("k",) if self.arch.kind[l] == "dplr" else ("q", "k", "v")))
                civ = [{"kind": "conv_tap", "layer": l, "arg": "k", "tap": None, "pos": "all", "input": inp} for inp in ("live", "clean")]
                lp = self._forward([ids] * 3, [[]] + [self._resolve_ivs(c, [i]) for i in civ], lp_pos=allp * 3)[0]
                r["conv_tap_none_logit_rel"] = float(max((lp[0] - x_).abs().max() for x_ in lp[1:]) / max(1.0, float(lp[0].abs().max())))
            except LabError as e:  # a layer without a short convolution (fla DeltaNet use_short_conv=False)
                r["conv_tap_note"] = str(e)
        reuse, on = {}, self.prefix_reuse
        try:
            for name, fn in () if soft else (("head_sweep", lambda: self.op_head_sweep(s_, d_, pos="decision")),
                             ("kernel_sweep", lambda: self.op_kernel_sweep(s_, d_, arg="q")),
                             ("state_sweep", lambda: self.op_state_sweep(d_, J))):
                out = []
                for flag in (True, False):
                    self.prefix_reuse = flag
                    out.append(np.load(fn()["array"]))
                reuse[name] = {"max_abs_diff": float(np.abs(out[0] - out[1]).max()), "max_abs_value": float(np.abs(out[1]).max())}
        finally:
            self.prefix_reuse = on
        mx = lambda key: max((r[key] for r in res.values() if r.get(key) is not None), default=0.0)  # noqa: E731
        checks = {"implicit_attention_recon": mx("recon_rel_err") <= 1e-5 * kg,
                  "c2_removal_identity": all(res[l]["c2_rel_err"] is not None for l in rec) and mx("c2_rel_err") <= 1e-5 * kg,
                  "subprop_equals_sub": mx("subprop_vs_sub_maxabs") <= (0.0 if self.device == "cpu" and k == 1.0 else 1e-5 * kg),
                  "E_equals_effective_keys": mx("E_vs_effective_keys_rel_err") <= 1e-5 * kg,
                  "conv_tap_none": mx("conv_tap_none_arg_rel_err") <= 1e-6 * k and mx("conv_tap_none_logit_rel") <= 1e-6 * kg * 10,
                  "prefix_reuse_vs_whole_rows": all(v["max_abs_diff"] <= 1e-5 * kg for v in reuse.values())}
        if soft:  # a hybrid: no prefix reuse (kvmask), so that check is empty; the softmax layers' key-mask identity instead
            checks["softmax_keymask_identity"] = mx("keymask_rel_err") <= 1e-5 * kg
        return {"passed": bool(all(checks.values())), "checks": checks, "entries": J, "at": P, "readout_pos": t, "per_layer": res,
                "prefix_reuse": reuse, "pair": f"{s_} -> {d_}",
                "criteria": "sum_j a v = o_t (rel <= 1e-5); removal changes o_t by -sum_J a v (rel <= 1e-5); at=max J+1 == 'end' (max abs 0.0 "
                            "on CPU, 1e-5 on GPU); E == effective-key sum (rel <= 1e-5); conv_tap None reproduces the argument (rel <= 1e-6) "
                            "and the logits (<= 1e-6 relative to the largest log-prob); prefix reuse vs whole rows for head_sweep / kernel_sweep / state_sweep (<= 1e-5); "
                            "x10 on GPU fp32 (conv_tap logits x100: observed 7e-6..5e-5 on 2.7B), looser by 1e3 outside fp32. Hybrids: the checks run on the linear layers; each softmax layer reports "
                            "keymask_rel_err (masking J from the queries >= P gives (o_t - sum_J p v) / (1 - sum_J p), rel <= 1e-5) and "
                            "prefix reuse is skipped (none on hybrids)"}

    def _control_null(self, layer: int | None = None, n_random: int = 20, seed: int = 0, dir: str | None = None,
                      src: str | None = None, dst: str | None = None):
        """Steering / ablating a RANDOM direction does ~nothing compared with the real one."""
        src, dst = self._ctl_pair(src, dst)
        c = self._get_ctx(dst)
        m = self._metric(c, None)
        l = int(round(0.75 * (self.L - 1))) if layer is None else int(layer)
        pos = self._pos(c, "decision")
        x = self._cached(dst, "resid", l)[pos].mean(0)
        v = self._dir(dir) if dir else (self._cached(src, "resid", l)[pos] - self._cached(dst, "resid", l)[pos]).mean(0)
        alpha = float(v.norm())
        vh = v / v.norm()
        g = torch.Generator().manual_seed(seed)
        R = torch.randn(n_random, self.d, generator=g)
        R = R / R.norm(dim=1, keepdim=True)
        dirs = [vh] + list(R)

        def run(alphas):
            sets = [self._resolve_ivs(c, [{"kind": "steer", "layer": l, "pos": "decision", "dir": d.tolist(), "alpha": a}])
                    for d, a in zip(dirs, alphas)]
            vals = self._eval_metric(c, m, [[]] + sets, batch=16)
            return [u - vals[0] for u in vals[1:]]
        st = run([alpha] * len(dirs))                          # add alpha * unit direction
        ab = run([-float(x @ d) for d in dirs])               # project the direction out of the residual at that position
        out = {"layer": l, "alpha": alpha, "dir": dir or "diffmeans(src - dst at decision)", "n_random": n_random}
        ok = True
        for k, arr in (("steer", st), ("ablate", ab)):
            real, null = arr[0], np.array(arr[1:])
            se = null.std(ddof=1) / np.sqrt(len(null)) if len(null) > 1 else 0.0
            centred = bool(abs(null.mean()) <= 3 * se + 1e-9)
            small = bool(np.sqrt((null ** 2).mean()) <= 0.5 * abs(real) and abs(null.mean()) <= 0.25 * abs(real))
            out[k] = {"real": real, "null_mean": float(null.mean()), "null_std": float(null.std(ddof=1)), "null_rms": float(np.sqrt((null ** 2).mean())),
                      "null_max_abs": float(np.abs(null).max()), "null": null.round(4).tolist(), "centred": centred,
                      "null_small_vs_real": small}
            if k == "steer":  # gating; the ablation numbers are reported (a real direction can be nearly orthogonal to the residual)
                ok &= small
        out["removed_norm"] = {"real": float(abs(x @ vh)), "random_mean": float(np.mean([abs(float(x @ d)) for d in R]))}
        out["passed"] = bool(ok)
        out["criteria"] = ("steering (gating): random-direction effects at the real direction's norm have rms <= 0.5 and |mean| <= 0.25 times "
                           "the effect of the real direction (`centred` = |mean| <= 3 SE is reported: a large random perturbation can shift "
                           "the metric systematically, which is why the mean is compared with the real effect instead). Ablation (projecting the direction out of "
                           "the residual; reported with the same flags, not gating)")
        return out

    def _induction_matrix(self, rows: list, period: int) -> np.ndarray:
        """Induction score [layers, heads], averaged over the repeated sequences `rows` (each a sequence made of two copies).
        Softmax layers: attention to the token after the earlier copy (fla transformer: kvmask probabilities); delta / DPLR layers:
        the share of the implicit attention, |a_{t,t-period+1}| / sum_j |a_{t,j}|, at the same positions."""
        S = np.zeros((self.L, self.H))
        soft = [l for l in range(self.L) if self._kvsoft(l)]  # kvmask softmax layers (fla transformer, hybrids)
        rec = [l for l in range(self.L) if self.arch.kind[l] in ("delta", "dplr")]
        if len(soft) + len(rec) == self.L:
            from .ops_state import arch_ia

            i = np.arange(period, 2 * period)
            for r in rows:
                if soft:
                    _, got = self._forward([r], [[]], capture={"k:p": soft}, lp_pos=[[]])
                    for l in soft:
                        sc = induction_scores(got["k:p"][l][0].numpy(), period)
                        S[l, :len(sc)] += sc / len(rows)
                if rec:
                    caps = self._state_capture(r, rec)[0]
                    for l in rec:
                        cn = self._canon_layer(l, caps[l])
                        sh = [arch_ia(cn, int(t))[0].abs() for t in i]  # [H, t + 1] each
                        sc = np.mean([(a[:, t - period + 1] / (a.sum(-1) + 1e-12)).numpy() for a, t in zip(sh, i)], 0)
                        S[l, :len(sc)] += sc / len(rows)
            return S
        prev = getattr(self.hf.config, "_attn_implementation", None) or "sdpa"
        self.hf.set_attn_implementation("eager")
        try:
            for r in rows:
                _, got = self._forward([r], [[]], capture={"attnw": list(range(self.L))}, lp_pos=[[]])
                for l in range(self.L):
                    S[l] += induction_scores(got["attnw"][l][0].float().numpy(), period) / len(rows)
        finally:
            self.hf.set_attn_implementation(prev)
        return S

    def _control_induction(self, n_seq: int = 6, period: int = 40, seed: int = 0, k: int = 3, n_random: int = 10):
        """Induction heads on repeated random token sequences are found (attention score) and matter (ablation)."""
        from .engine import LabError

        if self.arch.family == "hf_mamba2":
            raise LabError(arch.refusal(self.arch, "controls induction", "kernel", None, "controls patch / random / atp"))
        rng = np.random.default_rng(seed)
        V = self.hf.config.vocab_size
        seqs = [[int(t) for t in rng.integers(1000, min(V, 50000), period)] for _ in range(n_seq)]
        rows = [s + s for s in seqs]
        S = self._induction_matrix(rows, period)
        order = np.argsort(-S, axis=None)
        top = [(int(i // self.H), int(i % self.H)) for i in order[:k]]

        def logp(ivs, half):  # mean logp of the true next tokens in the first (half=0) or second (half=1) copy
            tot = []
            for r in rows:
                pos = list(range(half * period - 1 if half else 0, half * period + period - 1 if half else period - 1))
                c = {"ids": r, "spans": {}, "name": "_ind"}
                lp, _ = self._forward([r], [self._resolve_ivs(c, ivs)], lp_pos=[pos])
                tot.append(float(np.mean([lp[0][i, r[p + 1]] for i, p in enumerate(pos)])))
            return float(np.mean(tot))
        first, second = logp([], 0), logp([], 1)
        zero = lambda hs: [{"kind": "zero", "site": "head", "layer": l, "head": h, "pos": "all"} for l, h in hs]  # noqa: E731
        d_top = second - logp(zero(top), 1)
        pool = [u for u in self._head_units(range(self.L)) if u not in top]
        rr = np.random.default_rng(seed + 1)
        d_rand = [second - logp(zero([pool[j] for j in rr.choice(len(pool), min(k, len(pool)), replace=False)]), 1) for _ in range(n_random)]
        gain = second - first
        a, b, c3 = float(S.max()) >= 0.3, d_top > 0.1 and d_top > 3 * max(np.mean(d_rand), 0.0), gain > 1.0
        return {"passed": bool(a and b and c3), "period": period, "n_seq": n_seq, "top_heads": [[l, h, round(float(S[l, h]), 3)] for l, h in top],
                "max_score": float(S.max()), "score_median": float(np.median(S)), "chance_score": 1.0 / (2 * period),
                "logp_first_copy": first, "logp_second_copy": second, "copy_gain": gain,
                "ablate_top_k_drop": d_top, "ablate_random_k_drop_mean": float(np.mean(d_rand)), "ablate_random_k_drop_max": float(np.max(d_rand)),
                "checks": {"max_score>=0.3": a, "top_k_ablation_drop>0.1_and_>3x_random": bool(b), "copy_gain>1_nat": bool(c3)},
                "criteria": ("attention from second-copy position i to i-period+1 (mean over positions and sequences) >= 0.3 for some head; "
                             "zeroing the top-k such heads lowers the logp of the second copy by > 0.1 nats and > 3x a random k-head set; "
                             "the model copies at all (second-copy logp exceeds first-copy by > 1 nat)")}

    def _control_atp(self, k: int = 10, src: str | None = None, dst: str | None = None):
        """First-order AtP estimates agree with exact patching on the heads AtP ranks highest."""
        src, dst = self._ctl_pair(src, dst)
        r = self.op_atp(src=src, dst=dst, site="head", top=k)
        heads = [[l, h] for l, h, _ in r["top"]]
        est = {(l, h): e for l, h, e in r["top"]}
        ex = {(l, h): e for l, h, e in self.op_head_sweep(src=src, dst=dst, heads=heads)["per_head"]}
        ks = list(est)
        a, b = np.array([est[q] for q in ks]), np.array([ex[q] for q in ks])
        rho = _spearman(a, b)
        big = (np.abs(a) >= 0.02) | (np.abs(b) >= 0.02)
        sign = float((np.sign(a[big]) == np.sign(b[big])).mean()) if big.any() else None
        passed = bool(rho is not None and rho >= 0.5 and sign is not None and sign >= 0.7)
        return {"passed": passed, "pair": f"{src} -> {dst}", "spearman": rho, "sign_agreement": sign, "n_heads": len(ks),
                "heads": [[l, h, est[(l, h)], ex[(l, h)]] for l, h in ks], "heads_cols": ["layer", "head", "atp_est", "exact"],
                "sum_est_all_heads": r["sum_est_recovery"],
                "criteria": "over the top-k AtP heads: Spearman(est, exact) >= 0.5 and the signs agree on >= 70% of the heads with |value| >= 0.02"}

    def op_controls(self, which="all", layer: int | None = None, n_random: int = 20, seed: int = 0, dir: str | None = None,
                    src: str | None = None, dst: str | None = None):
        """Positive and null controls the ops must pass on the current model/backend before claims are trusted. which:
        'all' or a name / list from patch, random, induction, atp (CLI: which=random; which='["patch","atp"]'). Each returns passed + its numbers + its criterion; a
        passing result is remembered for this server session (claim_test warns when any is missing or failed, or when the
        weight edits differ from the ones active when the control ran).
        The pair: by default the built-in minimal pair, plain text without a chat template, question baked in (readout
        logp(' yes') - logp(' no') on the last token, empty suffix): src = _ctl_src 'The box on the kitchen table holds a red
        apple and a small brass key. Nothing else is in the box. Question: is the apple red? Answer:', dst = _ctl_dst (the
        same with 'green'; ~32 tokens, the two differ in one token). Pass src=, dst= (two of your contexts, equal length,
        each with a metric, best a baked one with an empty suffix) to run patch / random / atp / state on your own minimal
        pair instead, e.g. for a tokenizer that does not encode the built-in pair as two equal-length contexts (refused with
        a LabError saying so). induction uses its own random sequences.
        patch: src==dst patches (resid/attn/mlp/head, three layers, all positions) change the metric by 0 (tolerance 1e-3 in fp32,
          0.1 otherwise), and a complete patch (layer 0, all positions, question baked in) gives exactly the source's metric
          (recovery 1; checked as an absolute error because recovery is a ratio).
        random: steering by a random unit direction scaled to the real direction's norm (gating), and projecting a random direction
          out of the residual (reported), at `layer` (default 0.75 of the depth) on the decision token of dst, n_random
          draws: the null distribution (mean, std, rms, max) must be small next to the real effect (rms <= 0.5 * |real|,
          |mean| <= 0.25 * |real|; `centred` = |mean| <= 3 SE is also reported), where the 'real' direction is the src - dst
          difference of means at that site (or the registered direction `dir`; pass one that really moves the metric, e.g.
          the unembedding difference of the readout tokens at the last layer, if the src - dst direction has no effect at
          that site). It checks steering at the layer where that direction is causal (late: at mid layers the effect can be
          smaller than random noise); it does not test mid-layer readouts.
        induction: 6 random token sequences of length 40, repeated; the head attention score (to the token after the earlier copy)
          finds heads with score >= 0.3, ablating the top 3 hurts the second-copy logp > 3x a random 3-head set, and the model
          copies (> 1 nat). Cost ~ one eager forward per sequence plus ~(2 + n_random) ablated forwards per sequence.
        atp: AtP head estimates vs exact head patching on the top 10 AtP heads (src -> dst): Spearman >= 0.5, sign agreement >= 0.7.
        state (delta / DPLR layers; part of "all" on pure recurrent models; on a hybrid the
          checks run on its linear layers and each softmax layer reports its key-mask identity): implicit attention reconstructs
          every layer's kernel output, a single-layer state removal changes o_t by -sum_J a v, the propagated removal at max J + 1
          equals the post-pair one, E equals the effective-key sum, conv_tap None reproduces the captured argument, and prefix
          reuse equals whole rows for one head_sweep / kernel_sweep / state_sweep (all <= 1e-5 relative in fp32).
        Linear-recurrent models: patch adds kernel q / o own-value identities and an empty state removal (exactly 0 in fp32, same
          batch; the layer-0 full patch <= 1e-5; RWKV-7 also reports the full patch without v_first); induction scores delta / DPLR
          heads by the |a| share of the implicit attention on the token after the earlier copy (fla transformer: kvmask
          probabilities); HF Mamba2 runs patch / random / atp only.
        A model without induction heads (e.g. the random test model) correctly FAILS induction; failing is information, not an
        error. A random-weight model usually fails random too (on the tiny mocks the src - dst direction moves the readout by
        ~0.005, inside the null band); pass dir= (e.g. the unembedding difference of the readout tokens) to test steering.
        Side effects: without src= / dst= the controls build (and delete afterwards) the contexts _ctl_src and _ctl_dst,
        overwriting any of yours with those names.
        Cost: seconds on a GPU (patch ~2 s, null ~2 s, induction ~20 s, atp ~5 s)."""
        from .engine import LabError

        rec = all(k in ("delta", "dplr") for k in self.arch.kind)
        names = ([n for n in CONTROLS if n != "induction" or self.arch.family != "hf_mamba2"] + ([STATE_CONTROL] if rec else [])) \
            if which == "all" else [which] if isinstance(which, str) else list(which)
        bad = [n for n in names if n not in (*CONTROLS, STATE_CONTROL)]
        if bad:
            raise LabError(f"unknown controls {bad}; have {[*CONTROLS, STATE_CONTROL]}")
        st = self._cs()
        out = {}
        try:
            for n in names:
                t0 = time.time()
                r = {"patch": lambda: self._control_patch(src, dst), "induction": self._control_induction,
                     "atp": lambda: self._control_atp(10, src, dst), "state": lambda: self._control_state(src, dst),
                     "random": lambda: self._control_null(layer, n_random, seed, dir, src, dst)}[n]()
                r["secs"] = round(time.time() - t0, 1)
                out[n] = r
                st["controls"][n] = {"passed": r["passed"], "t": _now()[1], "weight_edits": sorted(self.orig_weights), "dtype": self.dtype}
        finally:
            if src is None:
                for c, _ in CTL_PAIR:
                    self.ctx.pop(c, None)
                    self._drop_cache(c)
        return {"controls": out, "passed": {n: out[n]["passed"] for n in out},
                "session": {c: st["controls"][c]["passed"] if c in st["controls"] else None for c in CONTROLS},
                "all_passed_this_session": all(c in st["controls"] and st["controls"][c]["passed"] for c in CONTROLS),
                "weight_edits": sorted(self.orig_weights), "dtype": self.dtype}


