"""Null models: does an op's result on the loaded model beat the same op on untrained copies of it? (`null_test`, and the
`null` key of a claim prediction.) One null in this version, kind "init": every decoder block is re-initialised with the
model class's own initialiser; embeddings, final norm and unembedding keep their loaded values. The whole procedure is
re-run on every draw, including any fit (`refit`) and any selection inside the op, and the loaded weights are put back bit
for bit afterwards, also after an error."""

from __future__ import annotations

import contextlib
import copy
import inspect
import time

import numpy as np
import torch

from ._errors import LabError

KINDS = ("init",)
# ops whose result is a measurement that can be re-run on another set of weights: they change no weights, register nothing but
# directions (sandboxed here) and use nothing fitted to the loaded weights except the directions they are given by name
NULL_OPS = ("ablate_sweep", "atp", "compare", "dataset_eval", "head_part_patch", "head_sweep", "patch_sweep", "path_patch",
            "path_sweep", "probe_train", "run")
FIT_OPS = ("das", "dir_diffmeans", "dir_lda", "eraser_fit", "probe_train")  # ops a `refit` step may call
MAX_DRAWS = 999
# result keys that hold recovery fractions, (m_patched - m_dst) / (m_src - m_dst). On a null model the denominator is an arbitrary
# number near zero, so the fraction is large by accident and even a perfect head does not beat it: `effect` is required there
RATIOS = {"atp": ("top", "recovery_est", "sum_est_recovery", "edges", "sum_score", "control"), "head_sweep": ("top", "per_head", "recovery", "sum_recovery"),
          "path_sweep": ("top", "sum_recovery")}
UNDEFINED = (LabError, ZeroDivisionError, FloatingPointError, np.linalg.LinAlgError, torch.linalg.LinAlgError)
FLAG = "_is_hf_initialized"  # transformers skips a tensor that carries it, so re-initialising a loaded model is otherwise a no-op

H0 = ("the loaded decoder blocks are one more random initialisation of this architecture (embeddings, final norm and unembedding "
      "as loaded)")
LIMITS = ["that the named component, direction or mechanism is the right one: the null only shows what an untrained model of this shape gives",
          "that other components or directions of the loaded model score as high (compare with random ones there: `controls "
          "which=random`, head_sweep with other heads, das `random`)",
          "a choice made before this test: heads, layers or directions picked by looking at the loaded model had a search that the null "
          "draws did not get, so p is too small; put the search inside (the whole sweep, `over`, `refit`)",
          "chance in the choice of prompts: the inputs are held fixed; test on held-out items with claim_register / claim_test"]


class _FreshDirs(dict):
    """The direction registry during a null run. Only directions read off the unembedding (which the null keeps) carry over;
    naming any other one raises, because it was made from the loaded weights and would not be re-made on a draw."""

    def __init__(self, dirs: dict):
        super().__init__({k: v for k, v in dirs.items() if v.get("unembed")})
        self.hidden = set(dirs) - set(self)

    def _check(self, k):
        if not super().__contains__(k) and k in self.hidden:
            raise LabError(_fitted_msg(k))

    def __contains__(self, k):
        self._check(k)
        return super().__contains__(k)

    def __getitem__(self, k):
        self._check(k)
        return super().__getitem__(k)

    def get(self, k, default=None):
        self._check(k)
        return super().get(k, default)


def _fitted_msg(name) -> str:
    return (f"direction {name!r} was made from the loaded weights, so a null draw would test a mismatched direction. Use refit="
            f"[{{\"op\": ..., \"args\": {{\"name\": {name!r}, ...}}}}] with the op that makes it ({', '.join(FIT_OPS)}): it is re-run on every draw")


def _check_spec(where: str, kind, draws, alpha, seed):
    if kind not in KINDS:
        raise LabError(f"{where}: kind must be one of {KINDS}")
    if isinstance(draws, bool) or not isinstance(draws, int) or not 1 <= draws <= MAX_DRAWS:
        raise LabError(f"{where}: draws must be an int in 1..{MAX_DRAWS}")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not 0 < alpha < 1:
        raise LabError(f"{where}: alpha must be a number in (0, 1)")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise LabError(f"{where}: seed must be an int >= 0")


def _min_draws(alpha: float) -> int:
    """The fewest draws whose floor 1 / (draws + 1) is <= alpha."""
    return int(np.ceil(1 / alpha - 1e-9)) - 1


def _strings(x) -> set:
    """Every string inside a JSON-like structure (dict values, not keys)."""
    if isinstance(x, str):
        return {x}
    if isinstance(x, dict):
        x = list(x.values())
    return set().union(*map(_strings, x)) if isinstance(x, (list, tuple)) and x else set()


def p_value(observed: float, null: list, tail: str = "greater") -> tuple[float, int]:
    """(p, number of draws at least as extreme). p = (1 + k) / (B + 1); an undefined draw (None) counts as extreme."""
    s = 1.0 if tail == "greater" else -1.0
    k = sum(v is None or s * v >= s * observed for v in null)
    return (1 + k) / (len(null) + 1), k


def null_summary(observed: float, null: list, tail: str, alpha: float) -> dict:
    p, _ = p_value(observed, null, tail)
    floor = 1 / (len(null) + 1)
    x = np.array([v for v in null if v is not None], float)
    st = {"mean": float(x.mean()), "sd": float(x.std(ddof=1)) if len(x) > 1 else None, "min": float(x.min()), "max": float(x.max())} if len(x) \
        else {"mean": None, "sd": None, "min": None, "max": None}
    return {"observed": observed, "null": {**st, "n_undefined": int(sum(v is None for v in null)), "n_ties": int((x == observed).sum())},
            "excess": observed - st["mean"] if len(x) else None, "p": p, "p_floor": floor, "alpha": alpha,
            "beats_null": None if floor > alpha + 1e-12 else bool(p <= alpha + 1e-12)}


class NullOps:
    """Mixin for Engine."""

    # ------------------------------------------------------------------ weights
    def _null_tensors(self) -> list:
        """[(name, tensor)] of every parameter and buffer inside the decoder blocks, each tensor once."""
        out = {}
        for l, lay in enumerate(self.arch.layers):
            for n, t in [*lay.named_parameters(), *lay.named_buffers()]:
                out.setdefault(id(t), (f"layers.{l}.{n}", t))
        return list(out.values())

    def _null_supported(self):
        """Refuses where a null run cannot work on this model or this machine (before anything is changed)."""
        if self.arch.family.startswith("fla"):
            raise LabError(f"null_test is not available for {self.arch.family} models: re-initialising fla blocks has not been validated. "
                           "Use controls which=random and the label-shuffled baseline of probe_train")
        need, free = sum(t.numel() * t.element_size() for _, t in self._null_tensors()), _free_ram()
        if free is not None and need > 0.9 * free:
            raise LabError(f"null_test keeps a copy of the decoder blocks in host memory: {need / 1e9:.1f} GB needed, {free / 1e9:.1f} GB available")

    @contextlib.contextmanager
    def _null_weights(self):
        """Yields draw(seed, b): put draw b in place of the decoder blocks. On exit, however it is reached, the weights that were
        loaded on entry are back bit for bit (checked)."""
        self._null_supported()
        T = self._null_tensors()
        base = [t.detach().clone().cpu() for _, t in T]
        first = [True]

        def draw(seed: int, b: int):
            self._null_reinit(int(np.random.SeedSequence([int(seed), int(b)]).generate_state(1)[0]))
            if first[0]:
                first[0] = False
                stale = [n for (n, t), w in zip(T, base) if t.ndim >= 2 and isinstance(t, torch.nn.Parameter) and torch.equal(t.detach().cpu(), w)]
                if stale:
                    raise LabError(f"null_test: the initialiser of {type(self.hf).__name__} left {len(stale)} block weights at their loaded values "
                                   f"(e.g. {stale[:3]}), so the draws would be partly trained")
        try:
            yield draw
        finally:
            with torch.no_grad():
                for (_, t), w in zip(T, base):
                    t.copy_(w.to(t.device))
            self.cache.clear()
            bad = [n for (n, t), w in zip(T, base) if not torch.equal(t.detach().cpu(), w)]
            if bad:
                raise RuntimeError(f"null_test could not restore {len(bad)} tensors (e.g. {bad[:3]}); restart the server before using this model")

    def _null_reinit(self, seed: int):
        """Re-initialise every decoder block with the model class's own _init_weights, children before parents (as
        transformers does), under a private RNG state."""
        cuda = [self.hf.lm_head.weight.device] if str(self.device).startswith("cuda") else []
        objs = [o for lay in self.arch.layers for o in (*lay.modules(), *lay.parameters(), *lay.buffers())]
        flags = [(o, o.__dict__.pop(FLAG)) for o in objs if FLAG in getattr(o, "__dict__", {})]
        try:
            with torch.no_grad(), torch.random.fork_rng(devices=cuda):
                torch.manual_seed(seed)
                for lay in self.arch.layers:
                    lay.apply(self.hf._init_weights)
        finally:
            for o, v in flags:
                setattr(o, FLAG, v)
            self.cache.clear()

    # ------------------------------------------------------------------ procedure
    @contextlib.contextmanager
    def _null_sandbox(self):
        """What the runs inside may not leave behind: directions, saved arrays. Sweep summaries are unrounded inside."""
        dirs, prec, save = self.dirs, getattr(self, "_prec", None), self.__dict__.get("_save_off", False)
        self._null_dirs, self._prec, self._save_off = dirs, "full", True
        try:
            yield
        finally:
            self.dirs, self._prec, self._save_off = dirs, prec, save
            del self._null_dirs

    def _null_run(self, refit: list, fn):
        """One run of the whole procedure on the current weights: fresh directions, the refit steps, then fn()."""
        self.dirs = _FreshDirs(self._null_dirs)
        for s in refit:
            getattr(self, f"op_{s['op']}")(**copy.deepcopy(s["args"]))
        return fn()

    def _null_draws(self, refit: list, fn, draws: int, seed: int) -> list:
        """fn()'s value on every draw; None where the op refuses or divides by zero there, or returns no finite number."""
        out = []
        with self._null_weights() as draw:
            for b in range(draws):
                draw(seed, b)
                try:
                    out.append(self._null_run(refit, fn))
                except UNDEFINED:
                    out.append(None)
        return out

    # ------------------------------------------------------------------ validation
    def _null_check_op(self, op: str, args: dict, measure, refit, where: str = "null_test") -> list:
        """Checks shared by null_test and claim_register; returns the normalised refit list."""
        self._null_supported()
        if op not in NULL_OPS:
            raise LabError(f"{where}: op {op!r} cannot be re-run on a null model; ops: {', '.join(NULL_OPS)}")
        paths = [measure] if isinstance(measure, str) else [measure["path"]] if "path" in measure else measure["minus"]
        if not (isinstance(measure, dict) and measure.get("effect")):
            for p in map(str, paths):
                k = p.split(".")
                # head_part_patch's `interaction` is a difference of recovery fractions, nested in its rows
                if k[0] in RATIOS.get(op, ()) or "recovery" in k or (op == "head_part_patch" and "interaction" in k):
                    raise LabError(f"{where}: {p!r} is a recovery fraction, whose denominator m_src - m_dst means nothing on an untrained model. "
                                   f"Use measure={{'path': {p!r}, 'effect': true, 'abs': true}} (the metric change m_patched - m_dst)")
        if refit is None:
            refit = []
        if not isinstance(refit, list) or not all(isinstance(s, dict) and set(s) <= {"op", "args"} and s.get("op") in FIT_OPS
                                                  and isinstance(s.get("args"), dict) for s in refit):
            raise LabError(f"{where}: refit is a list of {{\"op\": ..., \"args\": {{...}}}} with op one of {', '.join(FIT_OPS)}")
        for o, a in [(op, args), *((s["op"], s["args"]) for s in refit)]:
            try:
                inspect.signature(getattr(self, f"op_{o}")).bind(**a)
            except TypeError as e:
                raise LabError(f"{where}: bad args for op {o}: {e}") from None
        made = set()
        for s in refit:
            n = str(s["args"].get("name"))
            if s["op"] == "das":
                made |= {f"{n}_{i}" for i in range(int(s["args"].get("dim", 1)))}
            else:
                made |= {n, f"{n}_delta"} if s["op"] == "eraser_fit" else {n}
        hidden = {k for k, v in self.dirs.items() if not v.get("unembed")}
        for n in self._null_refs([args, *(s["args"] for s in refit)]):
            if n in hidden and n not in made:
                raise LabError(f"{where}: {_fitted_msg(n)}")
        return [{"op": s["op"], "args": s["args"]} for s in refit]

    def _null_refs(self, x) -> set:
        """Names of the directions that `args` uses: probe metrics (given, registered, or a context's / dataset's own), steering and
        projection directions, erasers. Refuses weight-diff interventions."""
        out, seen = set(), set()

        def walk(v):
            if isinstance(v, dict):
                if v.get("kind") == "delta":
                    raise LabError("null_test: a `delta` intervention is a difference to the loaded weights and has no meaning on a null model")
                for k, w in v.items():
                    if k in ("dir", "probe", "eraser") and isinstance(w, str):
                        out.add(w)
                    elif k == "dirs":
                        out.update(d for d in (w if isinstance(w, list) else [w]) if isinstance(d, str))
                    else:
                        walk(w)
            elif isinstance(v, (list, tuple)):
                for w in v:
                    walk(w)
            elif isinstance(v, str) and v not in seen:
                seen.add(v)
                if v in self.metrics:
                    walk(self.metrics[v])
                if v in self.ctx:
                    walk(self.ctx[v].get("metric"))
                if v in self.datasets:
                    walk(self.datasets[v].get("default_metric"))
                    for it in self.datasets[v]["items"]:
                        walk(it.get("metric"))
        walk(x)
        return out

    # ------------------------------------------------------------------ op
    def op_null_test(self, op: str, measure, args: dict | None = None, over: dict | None = None, refit: list | None = None,
                     draws: int = 19, alpha: float = 0.05, tail: str = "greater", seed: int = 0, kind: str = "init"):
        """Does a result beat the same analysis of an UNTRAINED copy of this model? Runs `op` on the loaded model, then `draws` more
        times with every decoder block re-initialised by the model class's own initialiser (embeddings, final norm and
        unembedding stay as loaded), and returns the Monte Carlo p-value of the observed number among the null ones. The loaded
        weights come back bit for bit, also after an error; directions, saved arrays and datasets are untouched. Run it before
        reading meaning into a probe accuracy or a sweep's top hit: untrained models give good-looking ones.
        op / args: one of ablate_sweep, atp, compare, dataset_eval, head_part_patch, head_sweep, patch_sweep, path_patch,
          path_sweep, probe_train, run, with its usual arguments. It is re-run whole on every draw, so a maximum inside it (the top
          head of a sweep) is re-selected there and the p-value accounts for the search. It cannot account for a search you made
          before: naming the head or layers you found by sweeping the loaded model gives a p that is too small. Test the whole sweep.
        measure: the number to compare, read from the op's result: a dotted path ("heldout_auc", "top.0.2"), {"path": p, "abs":
          true}, or {"minus": [p, q]} (e.g. ["metric_intervened", "metric"]). "effect": true multiplies a recovery fraction by
          m_src - m_dst, giving the metric change; it is required for recoveries, because on an untrained model that denominator
          is an arbitrary small number and the fraction is large by accident.
        over: {"<argument>": [values]}: also search over one argument, e.g. {"layer": [6, 14, 27]}. The statistic is the best value,
          in the observed run and in every draw; `per_value` gives each value's p adjusted for the search (max-T). Use this instead
          of one null_test per layer: it is cheaper, and the best of several separate p-values is not a p-value.
        refit: [{"op", "args"}] run before `op` on every draw, for a direction the analysis uses: ops das, dir_diffmeans, dir_lda,
          eraser_fit, probe_train. A direction already registered was made from the loaded weights, so naming one without its refit
          step is refused (directions read off the unembedding are fine). Your registered direction is not overwritten.
        draws: 19 is the fewest that can reach p = 0.05, and then only if no draw reaches the observed value; use 99 for p = 0.01 or
          when a draw comes close. tail: "greater" | "less". seed: draw b depends on (seed, b) only, so more draws extend the same list.
        Returns observed, null {mean, sd, min, max, n_undefined, n_ties}, excess (observed - null mean: read it next to p, a small
        excess can be significant), p = (1 + #{draws >= observed}) / (draws + 1), p_floor, beats_null (p <= alpha; null when draws are
        too few to tell), null_values, h0, does_not_rule_out, notes. A draw on which the op gives no number counts against you.
        One prompt gives a wide null (an untrained model prefers one of two tokens at random, by several logits), so average over
        items where you can: dataset_eval with measure "mean", or a claim.
        What it cannot say: that the component is the right one or better than others in the loaded model (`controls which=random`,
        other heads), or that it holds on other prompts (claim_register, whose predictions take the same null as a `null` key).
        Failing it does not show the loaded model lacks the structure.
        Cost: (draws + 1) x the op, plus a re-initialisation per draw (3 s for 0.6B parameters on 8 CPU cores) and a host-memory copy
        of the blocks (2 bytes x parameters in bf16). For probe_train pass n_perm=0. Not available for fla models.
        Example (CLI): interpctl null_test op=probe_train args='{"name": "animal", "pos_ctxs": ["a1", "a2"], "neg_ctxs": ["t1", "t2"],
          "n_perm": 0}' measure=heldout_auc over='{"layer": [6, 14, 27]}'"""
        from .ops_claim import _check_measure, _measure

        args = dict(args or {})
        _check_spec("null_test", kind, draws, alpha, seed)
        if tail not in ("greater", "less"):
            raise LabError("tail must be 'greater' or 'less' (for a two-sided test use measure={'path': ..., 'abs': true})")
        _check_measure(measure, "null_test")
        key, vals = None, [None]
        if over is not None:
            if not (isinstance(over, dict) and len(over) == 1 and isinstance(next(iter(over.values())), list) and next(iter(over.values()))):
                raise LabError('over must be {"<argument of op>": [value, ...]} with one argument, e.g. {"layer": [6, 14, 27]}')
            (key, vals), = over.items()
            if key in args:
                raise LabError(f"over: {key!r} is also in args")
        runs = [args if key is None else {**args, key: v} for v in vals]
        for a in runs:
            refit_ = self._null_check_op(op, a, measure, refit)
        fn, s = getattr(self, f"op_{op}"), 1.0 if tail == "greater" else -1.0

        def every():
            return [_measure(fn(**copy.deepcopy(a)), measure) for a in runs]

        def best():
            v = every()
            return None if any(x is None for x in v) else s * max(s * x for x in v)
        t0 = time.time()
        with self._null_sandbox():
            obs = self._null_run(refit_, every)
            if any(x is None for x in obs):
                raise LabError(f"null_test: the measure is null / nan on the loaded model ({obs}); nothing to compare")
            t1 = time.time()
            null = self._null_draws(refit_, best, draws, seed)
        T = s * max(s * x for x in obs)
        r = null_summary(T, null, tail, float(alpha))
        out = {"op": op, "measure": measure, "tail": tail, "kind": kind, "draws": draws, "seed": seed, **r}
        if key is not None:
            out["best"] = {key: vals[obs.index(T)]}
            out["per_value"] = [{key: v, "observed": x, "p_adj": p_value(x, null, tail)[0]} for v, x in zip(vals, obs)]
        out.update({"null_values": null, "h0": H0, "does_not_rule_out": LIMITS, "notes": self._null_notes(r, draws)})
        if self.orig_weights or self._edit is not None:
            out["notes"].append("weight edits are active: the observed value is the edited model's")
        out.update({"secs_observed": round(t1 - t0, 2), "secs_per_draw": round((time.time() - t1) / draws, 2)})
        return out

    @staticmethod
    def _null_notes(r: dict, draws: int) -> list:
        n, k = [], round(r["p"] * (draws + 1)) - 1
        if r["beats_null"] is None:
            n.append(f"underpowered: {draws} draws cannot give p <= {r['alpha']} (floor {r['p_floor']:.3g}); use draws >= {_min_draws(r['alpha'])}")
        elif r["beats_null"]:
            n.append(f"{k} of {draws} untrained copies of this model reach the observed value; read `excess` for how far apart they are")
        else:
            n.append(f"{k} of {draws} untrained copies of this model reach the observed value too, so it is not evidence of something learned; this does not "
                     "show that the loaded model lacks it (a measure at its ceiling cannot separate the two)")
        if r["null"]["n_undefined"]:
            n.append(f"{r['null']['n_undefined']} of {draws} draws gave no number (the op refused, or a ratio with m_src == m_dst); they count as "
                     "reaching the observed value")
        return n

    # ------------------------------------------------------------------ claims
    def _claim_check_null(self, q: dict, spec, item_args: list, heldout: str) -> dict:
        """The `null` key of prediction q, validated and with its defaults filled in (they are part of the registration hash)."""
        w = f"prediction {q['id']}: null"
        if not isinstance(spec, dict) or set(spec) - {"kind", "draws", "alpha", "seed", "refit"}:
            raise LabError(f"{w} is an object with keys kind, draws, alpha, seed, refit")
        out = {"kind": spec.get("kind", "init"), "draws": spec.get("draws", 19), "alpha": spec.get("alpha", 0.05), "seed": spec.get("seed", 0)}
        _check_spec(w, **out)
        if 1 / (out["draws"] + 1) > out["alpha"] + 1e-12:
            raise LabError(f"{w}: {out['draws']} draws cannot give p <= {out['alpha']}; use draws >= {_min_draws(out['alpha'])}")
        if q["compare"] == "between" or q["aggregate"] != "mean":
            raise LabError(f"{w} needs compare '>=' or '<=' and aggregate 'mean'")
        for a in item_args:  # every item's: a placeholder can name a different direction on each
            out["refit"] = self._null_check_op(q["op"], a, q["measure"], spec.get("refit"), w)
        self._null_check_heldout(w, out["refit"], heldout)
        return out

    def _null_check_heldout(self, where: str, refit: list, heldout: str):
        """Refuses a refit step that reads held-out data, by name or by content (the same tokens under another name)."""
        items = self._claim_items(heldout)
        shas, bad = {it["ids_sha"] for it in items}, {it["ctx"] for it in items} | {heldout}
        for n in sorted(_strings([s["args"] for s in refit])):
            names = [n] if n in self.ctx else []
            if n in self.datasets:
                names += [it["ctx"] for it in self._ds(n)["items"]]
            if n in bad or any(self._ctx_sha(c, self.ctx[c]) in shas for c in names if c in self.ctx):
                raise LabError(f"{where}: refit uses held-out data ({n!r}); fit on other contexts")

    def _claim_run_null(self, p: dict, items: list, n_boot: int) -> dict:
        """_claim_run_pred plus the null: the same aggregate on every draw. passed = threshold met and null beaten."""
        sp = p["null"]
        tail = "greater" if p["compare"] == ">=" else "less"
        f0, t0 = self.n_forward, time.time()
        with self._null_sandbox():
            r = self._null_run(sp["refit"], lambda: self._claim_run_pred(p, items, n_boot, {}))

            def value():
                x = self._claim_run_pred(p, items, 0, {})
                return x["value"] if x["n_missing"] <= r["n_missing"] else None
            null = [] if r["value"] is None else self._null_draws(sp["refit"], value, sp["draws"], sp["seed"])
        r["threshold_passed"] = r["passed"]
        if r["value"] is None:
            r["null"] = {"kind": sp["kind"], "beats_null": False, "notes": ["the measure is missing on every item"]}
        else:
            s = null_summary(r["value"], null, tail, sp["alpha"])
            r["null"] = {"kind": sp["kind"], "draws": sp["draws"], "seed": sp["seed"], "tail": tail, **s, "null_values": null, "h0": H0,
                         "does_not_rule_out": LIMITS[:3], "notes": self._null_notes(s, sp["draws"])}
        r["passed"] = bool(r["passed"] and r["null"]["beats_null"])
        r.update(forwards=self.n_forward - f0, secs=round(time.time() - t0, 1))
        return r


def _free_ram():
    """Bytes of host memory available, or None where /proc/meminfo does not exist."""
    try:
        with open("/proc/meminfo") as f:
            return next(int(x.split()[1]) * 1024 for x in f if x.startswith("MemAvailable"))
    except (OSError, StopIteration):
        return None
