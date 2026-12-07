"""Closed-form multi-example weight edits and the measurements they stand on (no gradient descent anywhere).

edit_lstsq fits ONE 2-D Linear weight to many (context, target) pairs at once: keys K = the inputs of the weight at the scored
position of each item, targets R = the change of the weight's output wanted there, and the minimum of
(1/n) ||dW K^T - R^T||_F^2 + lam tr(dW Cm dW^T) in closed form (MEMIT / ROME's least squares; float64, Cholesky / solve, never an
explicit inverse). The targets come from a registered direction ("dir") or are computed from a metric ("metric"): the smallest
output change that, linearised through everything downstream to the logits (gradients of the candidate logits with respect to
the weight's output at the readout position, by autograd of the forward pass: a measurement, not training), moves the metric by
what is missing. write_gain measures the same Jacobians per residual layer; dir_lda is the closed-form ridge / Fisher direction
between two groups of contexts at any capture site; dataset_acts dumps site activations."""

from __future__ import annotations

import contextlib
import math
import re

import numpy as np
import torch

from . import arch
from .ops_edit import _apply_diff, _jsonable


# ---------------------------------------------------------------------------------------------- pure math (unit-tested)
def lstsq_solve(K: torch.Tensor, R: torch.Tensor, lam: float, C: torch.Tensor | None = None) -> torch.Tensor:
    """dW [out, in] minimising (1/n) ||dW K^T - R^T||_F^2 + lam tr(dW Cm dW^T), K [n, in], R [n, out]; float64.
    Cm is C rescaled to mean(diag) = s (or s * I when C is None), s = mean(K^2) = mean diag of K^T K / n, so lam is relative to
    the key energy: dW = R^T K (K^T K + n lam Cm)^-1. Solved in the n x n dual (Cholesky whitening by Cm when given), which is
    the same dW; lam = 0 returns the minimum-Cm-norm least-squares solution (gelsd, rank-deficient keys allowed)."""
    K, R = K.double().cpu(), R.double().cpu()
    n, din = K.shape
    s = float((K ** 2).mean()) or 1.0
    M = n * float(lam)
    L = None
    if C is None:
        Kp = K / math.sqrt(s)
    else:
        C = C.double().cpu()
        C = 0.5 * (C + C.T)
        C = C * (s / (float(C.diagonal().mean()) or 1.0))
        jit = 0.0
        for _ in range(12):  # a covariance of fewer tokens than dimensions is singular: add the smallest jitter that factorises
            try:
                L = torch.linalg.cholesky(C + jit * s * torch.eye(din, dtype=C.dtype))
                break
            except RuntimeError:
                jit = 1e-10 if jit == 0 else jit * 10
        if L is None:
            from .engine import LabError

            raise LabError("the preservation covariance is not positive definite (even with jitter)")
        Kp = torch.linalg.solve_triangular(L, K.T, upper=False).T  # K L^-T
    if M > 0:
        A = Kp @ Kp.T + M * torch.eye(n, dtype=Kp.dtype)
        X = Kp.T @ torch.linalg.solve(A, R)  # Z^T, [in, out]
    else:
        X = torch.linalg.lstsq(Kp, R, driver="gelsd").solution
    dWT = X / math.sqrt(s) if L is None else torch.linalg.solve_triangular(L.T, X, upper=True)
    return dWT.T.contiguous()


def min_norm_ge(G: np.ndarray, c: np.ndarray, sweeps: int = 2000) -> np.ndarray:
    """argmin ||d|| subject to G d >= c (G [m, dim], m small). Projected Gauss-Seidel on the dual
    max_{mu >= 0} c.mu - 1/2 ||G^T mu||^2 (d = G^T mu); constraints already met cost nothing; a zero row of G that asks for
    more than 0 cannot be met and is ignored."""
    G, c = np.asarray(G, float), np.asarray(c, float)
    Q = G @ G.T
    mu = np.zeros(len(c))
    for _ in range(sweeps):
        chg = 0.0
        for j in range(len(c)):
            if Q[j, j] <= 1e-30:
                continue
            new = max(0.0, mu[j] + (c[j] - Q[j] @ mu) / Q[j, j])
            chg = max(chg, abs(new - mu[j]))
            mu[j] = new
        if chg <= 1e-13 * (1.0 + float(mu.max())):
            break
    return G.T @ mu


def pool_np(x: np.ndarray, how: str) -> float:
    """max | logsumexp | mean of a candidate-logit vector (float64)."""
    x = np.asarray(x, float)
    if how == "max":
        return float(x.max())
    if how == "mean":
        return float(x.mean())
    m = float(x.max())
    return m + math.log(float(np.exp(x - m).sum()))


def pool_weights(x: np.ndarray, how: str) -> np.ndarray:
    """d pool(x) / d x: one-hot at the argmax (max), softmax (logsumexp), uniform (mean)."""
    x = np.asarray(x, float)
    if how == "max":
        w = np.zeros(len(x))
        w[int(x.argmax())] = 1.0
        return w
    if how == "mean":
        return np.full(len(x), 1.0 / len(x))
    e = np.exp(x - x.max())
    return e / e.sum()


def _st(x) -> dict:
    x = np.asarray(x, float)
    if x.size == 0:
        return {"mean": None, "min": None, "max": None, "median": None}
    return {"mean": float(x.mean()), "min": float(x.min()), "max": float(x.max()), "median": float(np.median(x))}


def _frac(x, thr) -> float:
    return float((np.asarray(x) > thr).mean()) if len(x) else float("nan")


def item_target(z: np.ndarray, G: np.ndarray, na: int, pool: str, margin: float, mode: str, pool_mode: str):
    """Smallest output change delta [out] that, with the candidate logits linearised as z + G delta, brings the item's margin
    pool(a) - pool(b) to `margin` (mode "set": exactly, one equation along the pooled gradient) or to at least `margin`
    (mode "add": nothing when already met; for pool=max the exact minimum-norm solution of "the cheapest a-candidate beats every
    b-candidate by margin", a small quadratic program). pool_mode "mean" replaces the item's pool by the candidate mean.
    Returns (delta, margin_now, ok); ok=False when the gradient carries no signal (zero delta)."""
    how = pool if pool_mode == "metric" else "mean"
    za, zb, Ga, Gb = z[:na], z[na:], G[:na], G[na:]
    m_now = pool_np(za, how) - pool_np(zb, how)
    if mode == "add" and m_now >= margin:
        return np.zeros(G.shape[1]), m_now, True
    if how == "max" and mode == "add":
        best, best_n = np.zeros(G.shape[1]), math.inf
        for i in range(na):
            d = min_norm_ge(Ga[i][None, :] - Gb, margin - (za[i] - zb))
            if float(d @ d) < best_n:
                best, best_n = d, float(d @ d)
        return best, m_now, best_n > 1e-30
    g = pool_weights(za, how) @ Ga - pool_weights(zb, how) @ Gb
    gg = float(g @ g)
    if gg <= 1e-30:
        return np.zeros(G.shape[1]), m_now, False
    return (margin - m_now) / gg * g, m_now, True


def lin_margin(z: np.ndarray, G: np.ndarray, na: int, pool: str, delta: np.ndarray) -> float:
    """The item's margin with the candidate logits moved linearly by delta (z + G delta)."""
    zz = z + G @ delta
    return pool_np(zz[:na], pool) - pool_np(zz[na:], pool)


class LstsqOps:
    """Mixin for Engine (see engine.py for helpers: _pos, _forward, _cached, _ds, _ds_resolve, _params, ...)."""

    # ------------------------------------------------------------------ items and plans
    def _lst_sources(self, dataset, ctxs) -> list:
        """[(label, ctx dict, dataset dict | None, item | None)] of a dataset name or an explicit list of context names."""
        from .engine import LabError

        if (dataset is None) == (ctxs is None):
            raise LabError("give exactly one of dataset= (a dataset name) or ctxs= (a list of context names)")
        if dataset is not None:
            ds = self._ds(dataset)
            return [(it["ctx"], self._ds_ctx(it), ds, it) for it in ds["items"]]
        if not ctxs:
            raise LabError("ctxs is empty")
        return [(n, self._get_ctx(n), None, None) for n in ctxs]

    def _lst_tokens(self, cands: list, side: str, label: str) -> list[int]:
        from .engine import LabError

        out = []
        for x in cands:
            t = self._enc(x)
            if len(t) != 1:
                raise LabError(f"item {label!r}: candidate {x!r} of side {side!r} is {len(t)} tokens; the linearised margin needs "
                               f"single-token candidates")
            out.append(int(t[0]))
        return out

    def _lst_metric_plans(self, src: list, metric, pos) -> list[dict]:
        """One plan per item: the row (context + metric suffix), its readout position rp (the last token: where the candidate
        logits are read, and the only position whose weight output a closed-form target can be linearised for), candidate token
        ids (a then b), the pool. pos, when given, must be that position."""
        from .engine import LabError

        plans = []
        for label, c, ds, it in src:
            m = self._ds_resolve(ds, it, c, metric)
            if m["kind"] != "contrast":
                raise LabError(f"item {label!r}: a {m['kind']} metric; metric targets need contrast metrics "
                               f"({{'a': [...], 'b': [...], 'pool': 'max'}})")
            a, b = self._lst_tokens(m["a"], "a", label), self._lst_tokens(m["b"], "b", label)
            if set(a) & set(b):
                raise LabError(f"item {label!r}: candidates a and b share a token; the margin could not be raised")
            row = list(c["ids"]) + self._enc(m["suffix"])
            rp = len(row) - 1
            if pos is not None and (m["suffix"] or self._pos(c, pos) != [rp]):
                raise LabError(f"item {label!r}: in metric mode the key position is the readout position (the last token); "
                               f"pos={pos!r} is somewhere else. Later layers would carry the change there; use a dir target, "
                               f"or leave pos unset")
            plans.append({"label": label, "row": row, "rp": rp, "kpos": [rp], "cand": a + b, "na": len(a), "pool": m["pool"]})
        return plans

    # ------------------------------------------------------------------ one forward with keys / logits / gradients
    def _lst_batch(self, plans: list[dict], key_mod=None, tap_mod=None, mode: str = "none", add=None, grab=None) -> list[dict]:
        """One forward pass over the rows of `plans` (batched, right-padded). Per plan: "K" [len(kpos), in] float32 = the input of
        key_mod at its kpos (current weights); "z" [J] float64 = the candidate logits at the readout position rp (after the
        model's final softcap) when the plan has "cand"; with mode "full" "G" [J, out] float64 = d z_j / d (output of tap_mod at
        rp) by autograd through every later layer; with mode "direct" the same with respect to the final residual through the
        final norm and the unembedding only (later layers ignored). add=(module, vector) adds the vector to that module's output
        at each row's rp; grab=module returns "H" = its output at rp."""
        from .engine import LabError

        from . import nnrun

        rows = [p["row"] for p in plans]
        res = [{} for _ in plans]
        B = len(plans)
        cap, leaf = {}, {}
        prog = nnrun.Prog(self)  # the reads and writes of the one trace, issued in forward order
        if add is not None:
            mod, vec = add

            def addout(o):
                t = isinstance(o, tuple)
                h = (o[0] if t else o).clone()
                for b, p in enumerate(plans):
                    h[b, p["rp"]] += vec.to(device=h.device, dtype=h.dtype)
                return (h, *o[1:]) if t else h
            prog.on_output(mod, addout)
        if key_mod is not None:
            prog.on_input(key_mod, lambda x: cap.__setitem__("x", x.detach()))
        if grab is not None:
            prog.on_output(grab, lambda o: cap.__setitem__("g", nnrun.act(o).detach()))
        if mode == "full":
            def tap(o):
                t = isinstance(o, tuple)
                y = (o[0] if t else o).detach().requires_grad_(True)
                leaf["y"] = y
                return (y, *o[1:]) if t else y
            prog.on_output(tap_mod, tap)
        if mode == "direct":
            prog.on_output(self.layers[-1], lambda o: cap.__setitem__("h", nnrun.act(o).detach()))
        with self._forward_scope([[] for _ in plans]):
            ids, mask = self._pad(rows)
            # grad_kernels only for the autograd forward: it swaps exact kernels for differentiable ones (RWKV-7: fla's chunk)
            grad = mode == "full"
            with torch.inference_mode(False), (torch.enable_grad() if grad else torch.no_grad()), \
                    (arch.grad_kernels(self.arch) if grad else contextlib.nullcontext()):
                hs = nnrun.forward(self, prog, input_ids=ids, attention_mask=mask)["last_hidden_state"]
                ar = torch.arange(B, device=hs.device)
                rp = torch.tensor([p["rp"] for p in plans], device=hs.device)
                if key_mod is not None and "x" not in cap:
                    raise LabError("the module whose input is the key was never called by the forward pass")
                for b, p in enumerate(plans):
                    if "x" in cap:
                        res[b]["K"] = cap["x"][b, p["kpos"]].float().cpu()
                    if "g" in cap:
                        res[b]["H"] = cap["g"][b, p["rp"]].float().cpu()
                if all(p.get("cand") is None for p in plans):
                    return res
                if mode == "direct":
                    with torch.enable_grad():
                        x = cap["h"][ar, rp].clone().requires_grad_(True)
                        zz = self._logits(self.arch.final_norm(x)).float()
                        wrt = x
                        self._lst_grads(plans, res, zz, wrt, rp, ar, full=False)
                    return res
                zz, wrt = self._logits(hs[ar, rp]).float(), leaf.get("y")
                for b, p in enumerate(plans):
                    res[b]["z"] = zz[b, p["cand"]].detach().double().cpu().numpy()
                if mode == "full":
                    if wrt is None:
                        raise LabError("the module's output was never produced by the forward pass; nothing to differentiate")
                    self._lst_grads(plans, res, zz, wrt, rp, ar, full=True)
        return res

    def _lst_grads(self, plans, res, zz, wrt, rp, ar, full: bool):
        """res[b]["z"] / ["G"] from the candidate logits zz [B, V] and the tensor they are differentiated against."""
        from .engine import LabError

        B = len(plans)
        for b, p in enumerate(plans):
            res[b]["z"] = zz[b, p["cand"]].detach().double().cpu().numpy()
        J = max(len(p["cand"]) for p in plans)
        Gl = [[None] * len(p["cand"]) for p in plans]
        for j in range(J):
            sel = [(b, p["cand"][j]) for b, p in enumerate(plans) if len(p["cand"]) > j]
            tot = sum(zz[b, t] for b, t in sel)
            try:
                g = torch.autograd.grad(tot, wrt, retain_graph=j < J - 1)[0]
            except NotImplementedError as e:  # a fla kernel without a backward pass
                raise LabError(f"{self.arch.family}: the layer kernel has no backward pass ({e}); use linearize='direct' "
                               f"(final norm + unembedding only) or a dir target") from None
            except RuntimeError as e:
                raise LabError(f"the logits do not depend on that module's output at the readout position ({e})") from None
            g = g[ar, rp] if full else g
            for b, _t in sel:
                Gl[b][j] = g[b].double().cpu().numpy()
        for b in range(B):
            res[b]["G"] = np.stack(Gl[b])

    def _lst_measure(self, plans, batch=8, **kw) -> list[dict]:
        out, bs = [], max(1, int(batch))
        for k in range(0, len(plans), bs):
            out += self._lst_batch(plans[k: k + bs], **kw)
        return out

    @staticmethod
    def _lst_margins(plans, meas):
        """Measured margin of every item under its own pool, and under the candidate mean."""
        m_item = np.array([pool_np(r["z"][:p["na"]], p["pool"]) - pool_np(r["z"][p["na"]:], p["pool"]) for p, r in zip(plans, meas)])
        m_mean = np.array([pool_np(r["z"][:p["na"]], "mean") - pool_np(r["z"][p["na"]:], "mean") for p, r in zip(plans, meas)])
        return m_item, m_mean

    # ------------------------------------------------------------------ the parameter, its covariance
    def _lst_param(self, param, layer):
        from .engine import LabError

        pname = self._resolve_param(param, layer)
        W = self._params()[pname]
        emb = self.hf.get_input_embeddings().weight
        if W is emb or (W.data_ptr() == emb.data_ptr() and W.shape == emb.shape):
            raise LabError(f"{pname} is the input embedding (tied to lm_head when tie_word_embeddings is set): editing it would "
                           f"change the unembedding and every token's input at once. Edit a decoder-layer Linear (down_proj, "
                           f"o_proj, ...)")
        if W.dim() != 2 or not pname.endswith(".weight"):
            raise LabError(f"{pname} is not a 2-D weight matrix")
        mod = self.hf.get_submodule(pname[: -len(".weight")])
        if not isinstance(mod, torch.nn.Linear):
            raise LabError(f"{pname} belongs to a {type(mod).__name__}; edit_lstsq fits Linear modules")
        lm = getattr(self.hf, "lm_head", None)
        if mod is lm:
            raise LabError("lm_head is applied outside the decoder stack (and is tied to the input embedding in many models); "
                           "edit_lstsq fits decoder-layer Linears (down_proj, o_proj, ...)")
        m = re.search(r"layers\.(\d+)\.", pname)
        return pname, W, mod, (int(m.group(1)) if m else None)

    def _lst_cov(self, cov, preserve_texts, cov_lam, mod, pname, W, plyr):
        """(C [in, in] float64, description) or (None, None): the preservation second moment, damped by cov_lam * mean diag."""
        from .engine import LabError

        if cov is not None and preserve_texts:
            raise LabError("give cov= or preserve_texts=, not both")
        if cov is None and not preserve_texts:
            return None, None
        din = W.shape[1]
        if cov is not None:
            c = self.__dict__.get("_covs", {}).get(cov)
            if c is None:
                raise LabError(f"no covariance {cov!r}; run mlp_cov first (have {sorted(self.__dict__.get('_covs', {}))})")
            if "C" not in c:
                raise LabError(f"covariance {cov!r} was made by an older mlp_cov without C; re-run mlp_cov")
            if plyr is not None and c["layer"] != plyr:
                raise LabError(f"covariance {cov!r} is for layer {c['layer']}'s down_proj input, the edited weight is in layer {plyr}")
            if c["C"].shape[0] != din:
                raise LabError(f"covariance {cov!r} is {c['C'].shape[0]} x {c['C'].shape[0]} (a down_proj input) but {pname} has "
                               f"{din} inputs; use preserve_texts= for other weights")
            C, damp, how = c["C"].double(), float(c["lam"] if cov_lam is None else cov_lam), f"cov {cov!r}"
        else:
            C, n = None, 0
            for t in preserve_texts:
                ids = self.tok(t, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
                x = self._lst_inputs(mod, ids).double()
                C = x.T @ x if C is None else C + x.T @ x
                n += x.shape[0]
            C, damp, how = C / n, float(0.1 if cov_lam is None else cov_lam), f"{len(preserve_texts)} preservation texts ({n} tokens)"
        C = C + damp * float(C.diagonal().mean()) * torch.eye(din, dtype=C.dtype)
        return C, how

    def _lst_inputs(self, mod, ids) -> torch.Tensor:
        """Inputs [T, in] of a Linear module over one row of token ids (current weights)."""
        from . import nnrun

        got = {}
        with torch.no_grad():
            x = nnrun.read_input(self, mod, input_ids=ids)
        if x is not None:
            got["x"] = x[0]
        if "x" not in got:
            from .engine import LabError

            raise LabError("that module is never called by the forward pass")
        return got["x"]

    def _lst_set(self, W, B, total):
        """W <- (B + total).to(dtype) from the base values B: the stored delta replays bit-exactly in any dtype."""
        with torch.no_grad():
            W.copy_(B.to(W.dtype))
            _apply_diff(W, {"rows": None, "cols": None, "delta": total.float().to(W.device)})
        self.cache.clear()

    # ------------------------------------------------------------------ edit_lstsq
    def op_edit_lstsq(self, name: str, layer: int | None = None, param: str = "down_proj", dataset: str | None = None,
                      ctxs: list | None = None, metric=None, target: dict | None = None, lam: float = 0.01,
                      cov: str | None = None, preserve_texts: list | None = None, cov_lam: float | None = None, pos=None,
                      iters: int = 1, linearize: str = "full", tol: float = 1e-3, max_r_norm: float | None = None,
                      batch: int = 8, note: str = ""):
        """Closed-form multi-example edit of ONE 2-D Linear weight W (no gradient descent): fit dW to many (context, target)
        pairs at once and register it in the active edit session as a dense edit of kind 'lstsq' (edit_eval, edit_export,
        edit_rollback work as for edit_apply; rollback is bit-exact). It stacks on the session's earlier edits (keys are measured
        under the current weights). Example: interpctl edit_lstsq name=t layer=20 dataset=train
        target='{"kind":"metric","margin":2.0}' lam=0.01 iters=3 (after edit_begin name=t; train = a dataset whose items carry
        contrast metrics).
        Weight: param = a full name or a short name (down_proj default, o_proj, ...) with layer=, as edit_apply; any Linear that
        is not tied to the input embedding (embed_tokens, which a tied lm_head shares, and lm_head itself are refused). The full
        matrix only (no rows / cols / head).
        Items: dataset= (a dataset name) or ctxs= (a list of context names; metric= or each context's own metric). pos (default
        the last token; any position spec) is where W's input is read: key k_i = the input of W at that position under the
        current weights; every (item, position) is one pair.
        target = {"kind": "metric", "margin": m, "mode": "add"|"set", "pool": "metric"|"mean"}: the wanted change of W's output at
          item i is the smallest vector r_i (Euclidean norm, in W's output units: residual units for o_proj / down_proj) that, with
          the candidate logits linearised in r_i, moves the item's contrast metric (a: [good tokens], b: [bad tokens], single-token
          candidates, pool 'max' | 'logsumexp'; the logit margin of a contrast equals its log-prob margin) to `margin` nats.
          mode 'add' (default): only what is missing, target = max(now, margin); an item that already has the margin gets r_i = 0
          and is an anchor the edit must not disturb. pool=max is solved exactly in the linearisation (the cheapest a-token that
          beats every b-token by margin: a small QP). mode 'set': exactly `margin` (an item above it is pulled down), along the
          pooled gradient (pool max: the current best pair). pool 'mean': targets mean(a) - mean(b) instead of the item's pool.
          Metric mode reads the key at the readout position (the last token after the metric suffix): pos must not point elsewhere.
          linearize 'full' (default): d logit / d (W's output at the readout) by autograd through ALL later layers (first-order
          exact; Gemma-2's post-norms included). 'direct': through the final RMSNorm (gamma included), the softcap and the
          unembedding only, later layers ignored (o_proj / down_proj on models without sandwich norms: the cheap approximation, the
          write_gain direct path). Either is first order: a large margin leaves a miss. iters=k re-measures margins and gradients
          under the edited weights and solves for the remainder, up to k times (the stored edit is the sum), stopping when the
          mean shortfall is <= tol nats. max_r_norm caps ||r_i|| (a flat gradient would ask for a huge write).
        target = {"kind": "dir", "dir": name | [name per item], "coeff": c | [c per item], "unit": true}: r_i = c_i * the direction
          (unit-normalised by default, so coeff is in output-space norm units; unit=false takes the registered vector as is). Its
          length must equal W's output width (dir_save takes any length).
        Solve (float64, Cholesky / solve, no inverse): dW = R^T K (K^T K + n lam Cm)^-1, the minimiser of (1/n) ||dW K^T - R^T||_F^2
        + lam tr(dW Cm dW^T), K the keys, R the targets; Cm = the preservation second moment C rescaled to the keys' energy, or the
        identity: lam is relative (0.01 fits closely, 1 weighs preservation about equally, 0 = minimum-norm least squares: an exact
        fit when the keys are independent). C: cov=<name from mlp_cov> (that layer's down_proj), or preserve_texts=[...] (W's inputs
        over every token of the texts; any weight), damped by cov_lam (default: mlp_cov's lam; 0.1 for texts).
        Returns the edit's summary plus `fit` (n_items, n_pairs, in, out, rank of K, ||dW||_F and relative to ||W||_F, fit_residual =
        ||dW K^T - R^T||_F / ||R||_F of the first solve, target / current-output norms) and, in metric mode, `margin`: per item
        before / predicted change of the stored edit (its first solve's linearisation) / measured after (mean, min, max, frac > 0,
        frac >= margin), `per_iter`, and `array` (a .npy [item: margin before, predicted change, measured change]). Use float32
        for edits: a bf16 weight rounds away entries of dW below ~1/256 of the weight (`fro_realised` vs `dW_fro` shows it).
        Cost: one forward (+ backward for 'full') per item and iteration, one n x n solve (plus an in x in Cholesky with a
        covariance)."""
        from .engine import LabError

        s = self._edit_sess(name)
        self._edit_guard()
        lam, iters = float(lam), int(iters)
        if lam < 0 or iters < 1 or linearize not in ("full", "direct"):
            raise LabError("lam must be >= 0, iters >= 1, linearize 'full' | 'direct'")
        if not isinstance(target, dict) or target.get("kind") not in ("metric", "dir"):
            raise LabError("target must be {'kind': 'metric', 'margin': m, ...} or {'kind': 'dir', 'dir': name, 'coeff': c}")
        kind = target["kind"]
        tkeys = {"metric": {"kind", "margin", "mode", "pool"}, "dir": {"kind", "dir", "coeff", "unit"}}[kind]
        if set(target) - tkeys:
            raise LabError(f"unknown target keys {sorted(set(target) - tkeys)} for kind {kind!r}; keys: {sorted(tkeys)}")
        pname, W, mod, plyr = self._lst_param(param, layer)
        dout, din = W.shape
        src = self._lst_sources(dataset, ctxs)
        C, cov_how = self._lst_cov(cov, preserve_texts, cov_lam, mod, pname, W, plyr)
        margin = tmode = tpool = None
        if kind == "metric":
            margin, tmode, tpool = target.get("margin"), target.get("mode", "add"), target.get("pool", "metric")
            if not isinstance(margin, (int, float)) or isinstance(margin, bool):
                raise LabError("target.margin (nats) is required for kind 'metric'")
            if tmode not in ("add", "set") or tpool not in ("metric", "mean"):
                raise LabError("target.mode 'add' | 'set'; target.pool 'metric' | 'mean'")
            margin = float(margin)
            if linearize == "direct":
                if dout != self.d or mod is getattr(self.hf, "lm_head", None):
                    raise LabError("linearize='direct' reads gradients at the final residual: only for weights whose output is the "
                                   f"residual width {self.d} and is added to the residual (o_proj, down_proj)")
                if self._sandwich_norms():
                    raise LabError("linearize='direct' needs the output to add straight into the residual; this model post-norms "
                                   "o_proj / down_proj outputs (Gemma-2): use linearize='full'")
            plans = self._lst_metric_plans(src, metric, pos)
        else:
            names, coeffs = target.get("dir"), target.get("coeff", 1.0)
            if names is None:
                raise LabError("target.dir (a direction name, or one per item) is required for kind 'dir'")
            names = list(names) if isinstance(names, (list, tuple)) else [names] * len(src)
            coeffs = list(coeffs) if isinstance(coeffs, (list, tuple)) else [coeffs] * len(src)
            if len(names) != len(src) or len(coeffs) != len(src):
                raise LabError(f"target dir / coeff lists need one entry per item ({len(src)}), got {len(names)} / {len(coeffs)}")
            plans = []
            for (label, c, _ds, _it), dn, cf in zip(src, names, coeffs):
                v = self._dir_width(dn, dout, f"the output of {pname}").double()
                if target.get("unit", True):
                    if not float(v.norm()) > 0:
                        raise LabError(f"direction {dn!r} has zero norm")
                    v = v / v.norm()
                for p in self._pos(c, pos):
                    plans.append({"label": label, "row": list(c["ids"]), "kpos": [p], "rp": p, "cand": None, "r": float(cf) * v.numpy()})
        B = W.detach().float().clone()
        total = torch.zeros(B.shape, dtype=torch.float64)
        per_iter, first = [], None
        self._touch(s, pname)
        try:
            for it in range(iters if kind == "metric" else 1):
                meas = self._lst_measure(plans, batch, key_mod=mod, tap_mod=mod, mode="none" if kind == "dir" else linearize)
                K = torch.cat([r["K"] for r in meas]).double()
                if kind == "dir":
                    R = torch.tensor(np.stack([p["r"] for p in plans]), dtype=torch.float64)
                    dW = lstsq_solve(K, R, lam, C)
                    first = {"K": K, "R": R, "dW": dW}
                    total += dW
                    break
                m_item, m_mean = self._lst_margins(plans, meas)
                m_tp = m_item if tpool == "metric" else m_mean
                short = np.maximum(0.0, margin - m_tp) if tmode == "add" else np.abs(margin - m_tp)
                rec = {"iter": it, "margin_before": float(m_tp.mean()), "mean_shortfall": float(short.mean())}
                if it > 0 and rec["mean_shortfall"] <= float(tol):
                    per_iter.append({**rec, "converged": True})
                    break
                tg, nosig, capped = [], 0, 0
                for p, r in zip(plans, meas):
                    d, _m, ok = item_target(r["z"], r["G"], p["na"], p["pool"], margin, tmode, tpool)
                    nd = float(np.linalg.norm(d))
                    if max_r_norm is not None and nd > float(max_r_norm):
                        d, capped = d * (float(max_r_norm) / nd), capped + 1
                    tg.append(d)
                    nosig += int(not ok)
                R = torch.tensor(np.stack(tg), dtype=torch.float64)
                dW = lstsq_solve(K, R, lam, C)
                total += dW
                self._lst_set(W, B, total)
                dWk = (dW @ K.T).T.numpy()
                pred = np.array([lin_margin(r["z"], r["G"], p["na"], p["pool"], dk) for p, r, dk in zip(plans, meas, dWk)]) - m_item
                rec.update(step_fro=float(dW.norm()), fit_residual=float((dW @ K.T - R.T).norm() / max(float(R.norm()), 1e-30)),
                           n_no_signal=nosig, n_capped=capped, predicted_change_mean=float(pred.mean()))
                per_iter.append(rec)
                if it == 0:
                    first = {"K": K, "R": R, "dW": dW, "m_item": m_item, "m_tp": m_tp, "pred": pred}
            if kind == "dir":
                self._lst_set(W, B, total)
            after = self._lst_measure(plans, batch) if kind == "metric" else None
        except BaseException:
            with torch.no_grad():
                W.copy_(B.to(W.dtype))
            self.cache.clear()
            raise
        K, R, dW1 = first["K"], first["R"], first["dW"]
        delta = total.float().cpu()
        fro, wn = float(total.norm()), float(B.norm())
        fit = {"n_items": len(src), "n_pairs": int(K.shape[0]), "in": din, "out": dout, "rank": int(torch.linalg.matrix_rank(K)),
               "dW_fro": fro, "dW_rel": fro / max(wn, 1e-30), "lam": lam, "preservation": cov_how or "identity",
               "fit_residual": float((dW1 @ K.T - R.T).norm() / max(float(R.norm()), 1e-30)),
               "target_norm": _st(torch.linalg.norm(R, dim=1).numpy()), "output_norm_now": _st(torch.linalg.norm(K @ B.double().cpu().T, dim=1).numpy())}
        out = {"fit": fit}
        if kind == "dir":
            fit["achieved_norm"] = _st(torch.linalg.norm(K @ total.T, dim=1).numpy())
        else:
            ma_item, ma_mean = self._lst_margins(plans, after)
            ma_tp = ma_item if tpool == "metric" else ma_mean
            m0 = first["m_tp"]
            out["margin"] = {
                "target": margin, "mode": tmode, "pool": tpool,
                "before": {**_st(m0), "frac_pos": _frac(m0, 0.0), "frac_ge_target": float((m0 >= margin).mean())},
                "predicted_change": _st(first["pred"]),
                "after": {**_st(ma_tp), "frac_pos": _frac(ma_tp, 0.0), "frac_ge_target": float((ma_tp >= margin - 1e-6).mean())},
                "change": _st(ma_tp - m0), "metric_after_item_pool": _st(ma_item)}
            out["per_iter"] = per_iter
        args = _jsonable({"param": pname, "target": target, "lam": lam, "dataset": dataset, "ctxs": ctxs, "metric": metric, "cov": cov,
                          "preserve_texts": preserve_texts, "cov_lam": cov_lam, "pos": pos, "iters": iters, "linearize": linearize,
                          "n_items": len(src), "n_pairs": int(K.shape[0])})
        e = {"id": len(s["edits"]), "kind": "lstsq", "param": pname, "shape": [dout, din], "rows": None, "cols": None, "fro": fro,
             "rel": fro / max(wn, 1e-30), "n_changed": int((delta != 0).sum()), "args": args, "note": note, "delta": delta}
        s["edits"].append(e)
        s["kept"] = False
        fit["fro_realised"] = float((W.detach().float().cpu() - B.cpu()).norm())
        fit["target_over_output_norm"] = fit["target_norm"]["mean"] / max(fit["output_norm_now"]["mean"], 1e-30)
        if kind == "metric":
            out["array"] = self._save(np.stack([m0, first["pred"], ma_tp - m0], 1), f"lstsq_margins_{name}")  # [item: before, predicted change, measured change]
        return {"session": name, "n_edits": len(s["edits"]), **self._edit_summary(e), **out}

    # ------------------------------------------------------------------ write_gain
    def op_write_gain(self, layer: int, name: str, ctx: str | None = None, dataset: str | None = None, metric=None,
                      eps: list | None = None, total: bool = True, batch: int = 8):
        """How much metric does a unit of residual norm written after layer `layer` buy, at the readout position (the last token
        after the metric suffix) of one context (ctx=) or on average over a dataset (dataset=)? The metric is a contrast of
        single-token candidates (metric= or the context's / items' own), its logit margin pooled as the metric says.
        (a) direct path: g = d metric / d (final residual) through the final RMSNorm (gamma, the actual 1/rms at this input),
        the softcap and the unembedding, at the actual final residual: the gain in nats per unit of norm written along the best
        direction u = g / ||g|| is ||g|| (a dataset: g = the mean over items, so u is the best single direction for the mean
        metric); u is registered as direction `name` (unit norm). `per_item_gain` = mean ||g_i||, `cos_items` = mean cos(g_i, g).
        (b) first-order total (total=true): the same with respect to the residual after `layer` through ALL later layers (autograd
        of the whole forward at that position), direction registered as `<name>_total`.
        (c) measured: actually add eps * u to the residual after `layer` at the readout position (all later layers active) and
        report the change of the metric (mean over items) and delta / eps, for u = the direct direction and u = the total
        direction. gain_vs_direct = measured gain / direct gain: below 1 the later layers attenuate the write, above 1 they amplify
        it. eps (norm units, a list) defaults to [0.01, 0.05] x the mean residual norm there (`resid_norm`).
        Cost: a forward per item (+ a backward for the total), plus one forward per item per eps and direction."""
        from .engine import LabError

        if not 0 <= int(layer) < self.L:
            raise LabError(f"layer must be in 0..{self.L - 1}")
        layer = int(layer)
        if ctx is not None and dataset is None:
            src = self._lst_sources(None, [ctx])
        elif ctx is None and dataset is not None:
            src = self._lst_sources(dataset, None)
        else:
            raise LabError("give exactly one of ctx= or dataset=")
        plans = self._lst_metric_plans(src, metric, None)
        lay = self.layers[layer]

        def grad_of(meas):
            g = np.stack([pool_weights(r["z"][:p["na"]], p["pool"]) @ r["G"][:p["na"]] - pool_weights(r["z"][p["na"]:], p["pool"]) @ r["G"][p["na"]:]
                          for p, r in zip(plans, meas)])
            gm = g.mean(0)
            gn = float(np.linalg.norm(gm))
            cos = [float(x @ gm / (np.linalg.norm(x) * gn + 1e-30)) for x in g]
            return g, gm, gn, cos
        md = self._lst_measure(plans, batch, mode="direct", grab=lay)
        m0, _ = self._lst_margins(plans, md)
        gd, gmd, gnd, cosd = grad_of(md)
        if gnd <= 0:
            raise LabError("the metric has zero gradient at the final residual (saturated or constant); nothing to write along")
        ud = gmd / gnd
        hn = float(np.mean([np.linalg.norm(r["H"].numpy()) for r in md]))
        self.dirs[name] = {"vec": torch.tensor(ud, dtype=torch.float32), "layer": layer, "site": "resid", "norm": 1.0,
                           "how": f"write_gain direct-path dual direction (layer {layer})"}
        out = {"layer": layer, "n_items": len(plans), "metric_now": _st(m0), "resid_norm": hn, "dir": name,
               "direct": {"gain": gnd, "per_item_gain": float(np.linalg.norm(gd, axis=1).mean()), "cos_items": float(np.mean(cosd)),
                          "note": "nats of metric per unit norm written along dir, final norm + unembedding only (later layers frozen)"}}
        dirs = {"direct": ud}
        if total:
            mt = self._lst_measure(plans, batch, tap_mod=lay, mode="full")
            gt, gmt, gnt, cost = grad_of(mt)
            ut = gmt / max(gnt, 1e-30)
            self.dirs[name + "_total"] = {"vec": torch.tensor(ut, dtype=torch.float32), "layer": layer, "site": "resid", "norm": 1.0,
                                          "how": f"write_gain first-order total direction through all later layers (layer {layer})"}
            out["total_first_order"] = {"gain": gnt, "per_item_gain": float(np.linalg.norm(gt, axis=1).mean()), "cos_items": float(np.mean(cost)),
                                        "cos_with_direct": float(ud @ ut), "dir": name + "_total",
                                        "note": "d metric / d residual after `layer` through all later layers (first order)"}
            dirs["total"] = ut
        epsl = [float(e) for e in eps] if eps else [0.01 * hn, 0.05 * hn]
        meas = []
        for e in epsl:
            for tag, u in dirs.items():
                vec = torch.tensor(e * u, dtype=torch.float32)
                mm, _ = self._lst_margins(plans, self._lst_measure(plans, batch, add=(lay, vec)))
                d = float((mm - m0).mean())
                gain = d / e
                ref = gnd if tag == "direct" else out["total_first_order"]["gain"]
                meas.append({"eps": e, "eps_rel": e / hn if hn else None, "along": tag, "delta_metric": d, "gain": gain,
                             "gain_vs_direct": gain / gnd, "gain_vs_first_order": gain / max(ref, 1e-30)})
        out["measured"] = meas
        return out

    # ------------------------------------------------------------------ dir_lda
    def op_dir_lda(self, name: str, pos_ctxs: list, neg_ctxs: list, layer: int, pos="decision", site: str = "resid", lam: float = 0.1):
        """Closed-form ridge / Fisher (LDA) direction between two groups of contexts at any capture site (resid, attn, mlp,
        head sites, or the reader-space sites resid_norm | mlp_norm | final_norm | mlp_hidden): w = (S + lam * mean(diag S) * I)^-1
        (mu_pos - mu_neg), S = the pooled within-class covariance of the samples (every position of `pos` in every context is a
        sample), registered as direction `name` (not normalised; its norm is returned as `norm`). Projections are reported on the UNIT direction
        u = w / |w|, the same units as dir_project (which normalises): proj_pos / proj_neg = the class means' projections on u,
        `threshold` = their midpoint on u (the decision boundary: dir_project value > threshold -> pos side; the pos class is
        on the larger side, `pos_side` = +1 always, as w points from neg to pos), `margin` = proj_pos - proj_neg, and
        `raw_proj_pos` / `raw_proj_neg` / `raw_threshold` give the same on w itself (scaled by `norm`). lam is relative to the mean variance (0 = plain LDA,
        singular when the samples are fewer than the width; large lam -> the difference of means). Returns the separation
        (d' = sqrt(delta . w): the Mahalanobis distance of the class means), the training accuracy of the midpoint threshold on
        the projections, cos with the plain difference of means, the projection of each class mean, and the sample counts. No
        held-out check: use probe_train for that, or evaluate the direction on other contexts with dir_project."""
        from .engine import LabError

        if set(pos_ctxs) & set(neg_ctxs):
            raise LabError("a context is in both pos_ctxs and neg_ctxs")
        if not pos_ctxs or not neg_ctxs:
            raise LabError("need contexts in both groups")
        l = int(layer)

        def samples(ns):
            return torch.cat([self._cached(n, site, l)[self._pos(self._get_ctx(n), pos)].double().reshape(-1, self._cached(n, site, l).shape[-1])
                              for n in ns])
        Xp, Xn = samples(pos_ctxs), samples(neg_ctxs)
        mp, mn = Xp.mean(0), Xn.mean(0)
        Xc = torch.cat([Xp - mp, Xn - mn])
        S = Xc.T @ Xc / max(len(Xc) - 2, 1)
        D = mp - mn
        S = S + float(lam) * float(S.diagonal().mean() or 1.0) * torch.eye(S.shape[0], dtype=S.dtype)
        w = torch.linalg.solve(S, D)
        dprime = float(torch.sqrt(torch.clamp(D @ w, min=0)))
        thr = 0.5 * float((mp + mn) @ w)
        wn = float(w.norm())
        u = w / (wn or 1.0)  # dir_project projects on the unit direction: report in those units
        acc = float(0.5 * ((Xp @ w > thr).double().mean() + (Xn @ w <= thr).double().mean()))
        cos_dm = float(w @ D / (w.norm() * D.norm() + 1e-30))
        self.dirs[name] = {"vec": w.float(), "layer": l, "site": site, "norm": float(w.norm()), "how": "lda", "pos_ctxs": list(pos_ctxs),
                           "neg_ctxs": list(neg_ctxs), "lam": float(lam)}
        return {"name": name, "site": site, "layer": l, "dim": int(w.numel()), "norm": float(w.norm()), "d_prime": dprime,
                "train_acc": acc, "cos_diffmeans": cos_dm, "proj_pos": float(mp @ u), "proj_neg": float(mn @ u),
                "threshold": thr / (wn or 1.0), "margin": float((mp - mn) @ u), "pos_side": 1,
                "raw_proj_pos": float(mp @ w), "raw_proj_neg": float(mn @ w), "raw_threshold": thr,
                "n": {"pos": int(len(Xp)), "neg": int(len(Xn))}, "lam": float(lam),
                "note": "projections and threshold are on the unit direction (as dir_project); fit and accuracy on the same samples; "
                        "check on other contexts with dir_project"}

    # ------------------------------------------------------------------ dataset_acts
    def op_dataset_acts(self, dataset: str, layer: int, site: str = "resid", pos="decision", per: str = "item"):
        """Activations of every item of a dataset at (site, layer, pos), saved as a .npy on the server. site: any capture site,
        including the reader-space ones (resid_norm | mlp_norm | final_norm | mlp_hidden; see dir_diffmeans). per='item' (default):
        one row per item, the mean over the positions of `pos` -> [n, dim]; per='position': one row per position, plus a second
        array with the item index of each row. Returns the array path(s), shape, and the mean row norm."""
        from .engine import LabError

        if per not in ("item", "position"):
            raise LabError("per must be 'item' or 'position'")
        ds, rows, idx = self._ds(dataset), [], []
        for k, it in enumerate(ds["items"]):
            c = self._ds_ctx(it)
            a = self._cached(it["ctx"], site, int(layer))[self._pos(c, pos)]
            if per == "item":
                rows.append(a.mean(0))
            else:
                rows += list(a)
                idx += [k] * len(a)
        X = torch.stack(rows).float().numpy()
        out = {"dataset": dataset, "site": site, "layer": int(layer), "per": per, "shape": list(X.shape),
               "mean_row_norm": float(np.linalg.norm(X, axis=1).mean()), "array": self._save(X, f"acts_{site}_L{layer}_{dataset}")}
        if per == "position":
            out["item_index_array"] = self._save(np.array(idx), f"acts_idx_{dataset}")
        return out
