"""Trained probes and distributed alignment search (DAS) subspace interventions (feature 5)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from . import arch


def _orthonormal(M: torch.Tensor) -> torch.Tensor:
    """Orthonormal basis of the column span of M [d, k] (drops linearly dependent columns)."""
    U, S, _ = torch.linalg.svd(M.float(), full_matrices=False)
    return U[:, S > 1e-5 * S.max()]


def _rot(x: torch.Tensor) -> torch.Tensor:
    return torch.cat((-x[..., x.shape[-1] // 2:], x[..., : x.shape[-1] // 2]), dim=-1)


def _clone_tree(o):
    if torch.is_tensor(o):
        return o.clone()
    if isinstance(o, dict):
        return {k: _clone_tree(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return type(o)(_clone_tree(v) for v in o)
    return o


def _auc(score: np.ndarray, y: np.ndarray) -> float:
    """Mann-Whitney AUC with average ranks for ties; nan if one class is missing."""
    if y.min() == y.max():
        return float("nan")
    order = np.argsort(score, kind="stable")
    ranks = np.empty(len(score))
    s = score[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n1, n0 = int(y.sum()), int((1 - y).sum())
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _group_folds(pos_names: list, neg_names: list, cv: int, seed: int, groups: dict | None = None) -> list[list]:
    """Assign whole contexts to cv folds and return the held-out context names of each fold. Default: seeded shuffle,
    round-robin within each class, so every fold holds at least one context of each class. With groups
    {ctx: group}: whole groups (e.g. all variants built from one template instance) are assigned round-robin, so contexts of a
    group are never split across folds."""
    rng = np.random.RandomState(seed)
    folds = [[] for _ in range(cv)]
    if groups:
        names = list(pos_names) + list(neg_names)
        gs = list(dict.fromkeys(groups.get(n, n) for n in names))
        for k, i in enumerate(rng.permutation(len(gs))):
            folds[k % cv] += [n for n in names if groups.get(n, n) == gs[i]]
        return folds
    for names in (pos_names, neg_names):
        for k, i in enumerate(rng.permutation(len(names))):
            folds[k % cv].append(names[i])
    return folds


def _fit_logreg(X: torch.Tensor, y: torch.Tensor, l2: float, iters: int = 200):
    """min_{w,b} sum_i logloss_i + l2/2 ||w||^2 (bias unpenalised), float64 LBFGS. X [n, d] (already scaled)."""
    with torch.inference_mode(False), torch.enable_grad():
        X, y = X.clone(), y.clone()
        w = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True)
        b = torch.zeros((), dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=iters, tolerance_grad=1e-9, tolerance_change=1e-12, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(X @ w + b, y, reduction="sum") + 0.5 * l2 * (w * w).sum()
            loss.backward()
            return loss
        opt.step(closure)
    return w.detach().clone(), float(b.detach())


class SubspaceOps:
    """Mixin for Engine (see engine.py for helpers: _pos, _forward, _with_ivs, _cached, _eval_metric, ...)."""

    # ------------------------------------------------------------------ probes
    def op_probe_train(self, name: str, pos_ctxs: list, neg_ctxs: list, layer: int, pos="decision", sample_pos: int | None = None,
                       cv: int = 5, l2: float = 1.0, seed: int = 0, n_perm: int = 10, site: str = "resid", groups: dict | str | None = None):
        """Logistic-regression probe (positive class = pos_ctxs) on the residual at (layer, pos); saves its weight
        vector as direction <name> (usable as a probe metric / steering direction). site: resid (default), attn, mlp, ... or a
        reader-space site, the activation a weight actually reads: resid_norm (attention input of `layer`, behind its norm),
        mlp_norm (MLP input), final_norm (lm_head input; `layer` ignored), mlp_hidden (down_proj input, intermediate width); the
        direction then has that site's width.
        Samples: every position of `pos` in every context is one sample (sample_pos=n keeps at most n random
        positions per context). Features are centred on the training mean and divided by one global scalar (RMS
        feature value), objective = sum of logloss + l2/2 ||w||^2, bias unpenalised.
        Honest evaluation: cv folds are made of WHOLE contexts (never of positions within a context), each fold has
        at least one context per class (cv is reduced to min(cv, #pos ctxs, #neg ctxs)); reported accuracy is pooled
        over held-out samples, AUC is the mean of per-fold held-out AUCs. `train_acc` is the in-fold training
        accuracy, `gap` = train_acc - held-out acc. `chance_acc` = mean held-out accuracy with context labels shuffled
        (n_perm shuffles): when d >> n the probe separates ANY labels in training, so read only the held-out numbers.
        `cos_diffmeans` = cosine of the final weight (fit on all samples) with the difference of class means.
        groups: {ctx: group} (or 'prefix' = the part of the name before the last '_') keeps all contexts of a group in
        the same fold; use it when contexts of one template instance share all but one word or line, so a held-out context
        would otherwise have a near-duplicate in training (then cv <= number of groups).
        Cost: a few LBFGS fits on [n, d] (seconds); caches one forward per context. Caveat: contexts that differ in
        label AND in a nuisance feature (e.g. every positive context also has a longer prefix) cannot tell the two apart."""
        from .engine import LabError

        if set(pos_ctxs) & set(neg_ctxs):
            raise LabError("a context is in both pos_ctxs and neg_ctxs")
        pos_ctxs, neg_ctxs = list(dict.fromkeys(pos_ctxs)), list(dict.fromkeys(neg_ctxs))
        names = pos_ctxs + neg_ctxs
        if groups == "prefix":
            groups = {n: n.rsplit("_", 1)[0] for n in names}
        cv = min(int(cv), len(pos_ctxs), len(neg_ctxs), len(set((groups or {}).get(n, n) for n in names)))
        if cv < 2:
            raise LabError("need at least 2 contexts per class for held-out evaluation")
        rng = np.random.RandomState(seed)
        X, y, grp = [], [], []
        for n in names:
            c = self._get_ctx(n)
            ps = self._pos(c, pos)
            if sample_pos and len(ps) > sample_pos:
                ps = sorted(rng.choice(ps, int(sample_pos), replace=False).tolist())
            h = self._cached(n, site, int(layer))[ps].double()
            X.append(h)
            y += [1.0 if n in pos_ctxs else 0.0] * len(ps)
            grp += [n] * len(ps)
        X, y, grp = torch.cat(X), torch.tensor(y, dtype=torch.float64), np.array(grp)

        def fit(tr: np.ndarray, yy: torch.Tensor):
            mu = X[tr].mean(0)
            sc = float(((X[tr] - mu) ** 2).mean().sqrt()) or 1.0
            w, b = _fit_logreg((X[tr] - mu) / sc, yy[tr], l2)
            return w / sc, float(b - (mu @ (w / sc)))  # score(x) = x @ w_orig + b_orig

        def cv_eval(pos_n, neg_n, labels):
            fl = _group_folds(pos_n, neg_n, cv, seed, groups)
            yy = torch.tensor([labels[g] for g in grp], dtype=torch.float64)
            accs_tr, aucs, nte, correct = [], [], 0, 0
            for held in fl:
                te = np.isin(grp, held)
                w, b = fit(~te, yy)
                sc_te, sc_tr = (X[te] @ w + b).numpy(), (X[~te] @ w + b).numpy()
                yt, ytr = yy[te].numpy(), yy[~te].numpy()
                correct += int(((sc_te > 0) == (yt > 0.5)).sum())
                nte += int(te.sum())
                accs_tr.append(float(((sc_tr > 0) == (ytr > 0.5)).mean()))
                aucs.append(_auc(sc_te, yt))
            return fl, correct / nte, float(np.mean([a for a in aucs if a == a] or [float('nan')])), float(np.mean(accs_tr))
        labels = {n: (1.0 if n in pos_ctxs else 0.0) for n in names}
        folds, acc, auc, tr_acc = cv_eval(pos_ctxs, neg_ctxs, labels)
        chance = []
        for k in range(int(n_perm)):
            perm = np.random.RandomState(seed + 1000 + k).permutation(len(names))
            shuf = {n: labels[names[perm[i]]] for i, n in enumerate(names)}
            pn = [n for n in names if shuf[n] > 0.5]
            nn = [n for n in names if shuf[n] < 0.5]
            if min(len(pn), len(nn)) < cv:
                continue
            chance.append(cv_eval(pn, nn, shuf)[1])
        w, b = fit(np.ones(len(grp), dtype=bool), y)
        dm = (torch.stack([X[grp == n].mean(0) for n in pos_ctxs]).mean(0) - torch.stack([X[grp == n].mean(0) for n in neg_ctxs]).mean(0))
        cos_dm = float(w @ dm / (w.norm() * dm.norm() + 1e-30))
        final_acc = float((((X @ w + b) > 0) == (y > 0.5)).double().mean())
        self.dirs[name] = {"vec": w.float().clone(), "layer": int(layer), "site": site, "norm": float(w.norm()), "how": "probe_lr",
                           "pos_ctxs": pos_ctxs, "neg_ctxs": neg_ctxs, "l2": l2}
        return {"name": name, "layer": int(layer), "n": {"pos_ctxs": len(pos_ctxs), "neg_ctxs": len(neg_ctxs), "samples": int(len(y)),
                                                         "samples_pos": int((y > 0.5).sum()), "samples_neg": int((y < 0.5).sum()), "d": int(X.shape[1])},
                "cv": cv, "heldout_acc": acc, "heldout_auc": auc, "train_acc": tr_acc, "gap": tr_acc - acc,
                "chance_acc": float(np.mean(chance)) if chance else None, "final_train_acc": final_acc, "cos_diffmeans": cos_dm,
                "folds": [sorted(f) for f in folds], "norm": float(w.norm()),
                "grouped": bool(groups), "note": "held-out folds are whole contexts; see chance_acc for the label-shuffled baseline"}

    # ------------------------------------------------------------------ DAS
    def _kv_prefix(self, j: int, x_in: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        """Keys/values of layer j for positions whose layer input x_in [p0, d] is unchanged by the intervention."""
        att, lay = self.layers[j].self_attn, self.layers[j]
        h = lay.input_layernorm(x_in)
        nkv = self.hf.config.num_key_value_heads  # explicit: an empty prefix (p0 = 0) cannot infer it from -1
        k = att.k_proj(h).view(x_in.shape[0], nkv, self.hd)
        k = (att.k_norm(k) if hasattr(att, "k_norm") else k).transpose(0, 1)
        v = att.v_proj(h).view(x_in.shape[0], nkv, self.hd).transpose(0, 1)
        return (k * cos + _rot(k) * sin), v

    def _tail_layer(self, j: int, x: torch.Tensor, r: dict) -> torch.Tensor:
        """Decoder layer j on the tail positions p0.. only (x [Tt, d]); earlier positions enter as cached keys/values.
        Qwen3 (q/k norms) and Llama (none): SDPA with the layer's scale. Gemma-2: the explicit eager computation (scale
        query_pre_attn_scalar**-0.5, logit softcap, the layer's sliding-window mask), post_attention_layernorm on the
        attention output and pre/post_feedforward_layernorm around the MLP (headmath.layer)."""
        from . import headmath as hm

        sp = hm.layer(self, j)
        lay, att = sp.lay, sp.att
        Tt = x.shape[0]
        h = lay.input_layernorm(x)
        q = att.q_proj(h).view(Tt, -1, self.hd)
        k = att.k_proj(h).view(Tt, -1, self.hd)
        q = (att.q_norm(q) if sp.q_norm is not None else q).transpose(0, 1)
        k = (att.k_norm(k) if sp.k_norm is not None else k).transpose(0, 1)
        v = att.v_proj(h).view(Tt, -1, self.hd).transpose(0, 1)
        cos, sin = r["cos"], r["sin"]
        q, k = q * cos + _rot(q) * sin, k * cos + _rot(k) * sin
        K0, V0 = r["kv"][j]
        rep = self.H // k.shape[0]
        K, V = torch.cat([K0, k], 1).repeat_interleave(rep, 0), torch.cat([V0, v], 1).repeat_interleave(rep, 0)
        mask = r["mask"]
        if sp.window:
            mask = mask & hm.window_mask(r["T"], sp.window, r["T"] - Tt).to(mask.device)
        if sp.softcap or sp.window:  # as the eager attention of Gemma-2 (SDPA has no softcap)
            s = hm.softcap(torch.matmul(q, K.transpose(1, 2)) * sp.scale, sp.softcap)
            s = s.masked_fill(~mask[None], float("-inf"))
            a = torch.matmul(torch.softmax(s, -1, dtype=torch.float32).to(q.dtype), V)[None]
        else:
            a = F.scaled_dot_product_attention(q[None], K[None], V[None], attn_mask=mask, scale=att.scaling)
        o = att.o_proj(a[0].transpose(0, 1).reshape(Tt, -1))
        x = x + (sp.post_attn(o) if sp.post_attn is not None else o)
        m = lay.mlp(sp.pre_mlp(x))
        return x + (sp.post_mlp(m) if sp.post_mlp is not None else m)

    def _das_plan(self, cd: dict, cs: dict, m: dict, l: int, pos):
        """Everything needed to evaluate dst's metric after an interchange at (layer l, pos) without recomputing anything
        the interchange cannot change: per metric row, dst's clean residual at l for the positions p0.. (p0 = first
        intervened position), cached layer-j keys/values for positions < p0, and src's residual at the matched
        positions. Only the tail p0.. is re-run through layers l+1.. (cheap for 'decision': one token)."""
        from .engine import LabError
        dpos = self._pos(cd, pos)
        spos = self._map_pos(cd, cs, dpos, pos)
        p0 = min(dpos)
        sval = self._cached(cs["name"], "resid", l)[spos].to(self.device)
        if "probe" in m:
            end = int(m["layer"])
            if end < l:
                raise LabError(f"probe layer {end} is below the intervention layer {l}: the interchange cannot change it")
            v = self._dir(m["probe"]).float()
            rows = [cd["ids"]]
            res = [lambda j: self._cached(cd["name"], "resid", j)]
            terms = [("probe", 0, self._pos(cd, m.get("pos", "decision")), (v / v.norm()).to(self.device))]
        else:
            end = self.L - 1
            ta, tb = self._enc(m["a"]), self._enc(m["b"])
            if not m.get("suffix") and len(ta) == 1 and len(tb) == 1:  # one row: the answer forms at the last context token
                T = len(cd["ids"])
                rows, res = [cd["ids"]], [lambda j: self._cached(cd["name"], "resid", j)]
                terms = [("lp", 0, [T - 1], ta, 1.0), ("lp", 0, [T - 1], tb, -1.0)]
            else:
                rows, spans = self._metric_rows(cd, m)
                res, terms = [], []
                for q, (s, e, toks) in enumerate(spans):
                    _, got = self._forward([rows[q]], [[]], capture={"resid": list(range(l, end))}, lp_pos=[[]])
                    res.append(lambda j, g=got: g["resid"][j][0])
                    terms.append(("lp", q, list(range(s - 1, e - 1)), toks, 1.0 if q == 0 else -1.0))
        out_rows = []
        for ids, rs in zip(rows, res):
            T = len(ids)
            x_l = rs(l).to(self.hf.dtype)[:T].to(self.device)
            dummy = x_l[None]
            cos, sin = self.hf.model.rotary_emb(dummy, torch.arange(T, device=self.device)[None])
            cos, sin = cos[0], sin[0]
            kv = {j: self._kv_prefix(j, rs(j - 1).to(self.hf.dtype)[:p0].to(self.device), cos[:p0], sin[:p0]) for j in range(l + 1, end + 1)}
            mask = torch.arange(T, device=self.device)[None] <= torch.arange(p0, T, device=self.device)[:, None]
            out_rows.append({"T": T, "x0": x_l[p0:], "kv": kv, "cos": cos[p0:], "sin": sin[p0:], "mask": mask,
                             "res_end": rs(end).to(self.hf.dtype)[:T].to(self.device) if "probe" in m else None})
        return {"rows": out_rows, "p0": p0, "dtail": torch.tensor([p - p0 for p in dpos], device=self.device), "sval": sval,
                "terms": terms, "end": end}

    def _plan_values(self, plans: list, l: int, Q: torch.Tensor) -> torch.Tensor:
        """Metric of each plan after swapping the span(Q) component of dst's residual at (l, plan positions) for src's;
        differentiable in Q (call inside a grad context with non-inference plan tensors)."""
        dev, Qd = self.device, Q.to(self.device).float()
        out = []
        for p in plans:
            hend = []
            for r in p["rows"]:
                x0 = r["x0"]
                x = x0[p["dtail"]].float()
                h = x0.clone()
                h[p["dtail"]] = (x + ((p["sval"].float() - x) @ Qd) @ Qd.T).to(x0.dtype)
                for j in range(l + 1, p["end"] + 1):
                    h = self._tail_layer(j, h, r)
                hend.append(h)
            val = 0.0
            for t in p["terms"]:
                h = hend[t[1]]
                if t[0] == "probe":
                    rows = torch.stack([h[q - p["p0"]] if q >= p["p0"] else p["rows"][0]["res_end"][q] for q in t[2]])
                    val = val + rows.float().mean(0) @ t[3]
                else:
                    ps = torch.tensor([q - p["p0"] for q in t[2]], device=dev)
                    lg = torch.log_softmax(self._logits(self.hf.model.norm(h[ps])).float(), -1)
                    val = val + t[4] * lg[torch.arange(len(t[3])), torch.tensor(t[3])].sum()
            out.append(torch.as_tensor(val, device=dev, dtype=torch.float32))
        return torch.stack(out)

    def _pair_info(self, pairs, metric):
        info = []
        for s, d in pairs:
            cs, cd = self._get_ctx(s), self._get_ctx(d)
            m = self._metric(cd, metric)
            info.append({"src": s, "dst": d, "cs": cs, "cd": cd, "m": m, "m_src": self._eval_metric(cs, m, [[]])[0],
                         "m_dst": self._eval_metric(cd, m, [[]])[0]})
        return info

    def _subspace_recovery(self, info: list, l: int, pos, bases: dict, exact: bool = True) -> dict:
        """Recovery per pair for each named basis [d, k] plus 'full' (whole-residual patch). exact: engine forward with
        the 'subpatch' / 'patch' ivs (independent of the training path); otherwise the cheap tail path used in training."""
        out = {k: [] for k in bases}
        out["full"] = []
        for p in info:
            names = list(bases)
            if exact:
                sets = [self._resolve_ivs(p["cd"], [{"kind": "subpatch", "src": p["src"], "layer": l, "pos": pos,
                                                      "dirs": [Q[:, i] for i in range(Q.shape[1])]}]) for Q in bases.values()]
                sets.append(self._resolve_ivs(p["cd"], [{"kind": "patch", "site": "resid", "src": p["src"], "layer": l, "pos": pos}]))
                vals = self._eval_metric(p["cd"], p["m"], sets)
            else:
                plan = self._das_plan(p["cd"], p["cs"], p["m"], l, pos)
                vals = [float(self._plan_values([plan], l, Q)[0]) for Q in list(bases.values()) + [torch.eye(self.d)]]
            den = p["m_src"] - p["m_dst"]
            for k, v in zip(names + ["full"], vals):
                out[k].append((v - p["m_dst"]) / den if abs(den) > 1e-6 else float("nan"))
        return out

    def op_das(self, name: str, pairs: list, layer: int, pos="decision", dim: int = 1, metric=None, test_pairs: list | None = None,
               steps: int = 200, lr: float = 1e-2, init: str = "random", seed: int = 0, n_random: int = 5, chunk: int = 4, exact: bool = True):
        """Distributed alignment search: learn an orthonormal basis R [d, dim] (QR of a free matrix, Adam) such that
        interchanging the R-subspace of the residual at (layer, pos) from src into dst moves dst's metric to src's
        metric, for each [src, dst] in pairs. Loss = mean over pairs of (m_patched - m_src)^2 (raw metric units, with
        m_patched the metric after the interchange; the metric is the context's default unless `metric` is given).
        The interchange replaces dst's component in span(R) by src's and keeps dst's orthogonal complement (iv kind
        'subpatch'); dim = d is the full residual patch. Saves the learned orthonormal basis as directions
        <name>_0..<name>_{dim-1} (use as ivs {"kind":"subpatch","src":..,"layer":..,"pos":..,"dirs":[...]}).
        Reported: recovery = (m_patched - m_dst) / (m_src - m_dst), mean over pairs, on the training pairs and on
        test_pairs (held out: pass pairs from other gaps / the other order / other prefixes), each computed by the
        exact engine path (not the training path), next to baselines at the same (layer, pos, dim): `full_patch` (whole
        residual, the ceiling at this site), `diffmeans` (top-dim right singular vectors of the stacked src-dst
        residual differences of the TRAINING pairs; for dim 1 the mean-difference direction) and `random` (mean over
        n_random random orthonormal subspaces). init: 'random' or 'diffmeans' (first column = diff-means direction;
        then high recovery proves little about the search). pos may be a span (equal-length src/dst) or 'decision'.
        Cost: training re-runs only the positions from the first intervened one onward through the layers above
        `layer` (keys/values of earlier positions are cached): ~0.1-1 s per step for pos='decision'. Evaluation
        (exact=true, default) is one full forward per (pair, basis) -- 2 rows each, (3+n_random) bases -- so ~1 s per
        pair per basis on a 1.7B model at ~1000 tokens; exact=false evaluates with the training path instead (identical
        up to rounding, verified in tests; ~100x cheaper), use it for sweeps over layer/dim and confirm winners exactly.
        Caveats: DAS fits the metric, not the activations, so it can exceed full_patch (flagged): that is steering, not
        interchange of an existing feature. A dim-k subspace of a d-dim stream can fit a small training set by memorising it; trust only
        test recovery, and compare with `random`/`diffmeans`. Readout metrics with a suffix use only context positions
        for the interchange (suffix tokens are recomputed from the patched context).
        Families: Qwen3, Llama and Gemma-2. The interchange itself is a residual-stream operation (no head-level
        decomposition), so it is exact on every one of them; the training path (exact=false) re-implements their decoder
        layers (Gemma-2: query_pre_attn_scalar scale, attention logit softcap, sliding-window layers, sandwich norms, final
        logit softcap) and is checked against the engine's own forward (support-matrix identity)."""
        self._need("hf_attention", "das")
        self._need("head_math", "das")
        from .engine import LabError

        l, k = int(layer), int(dim)
        if not 1 <= k <= self.d:
            raise LabError(f"dim must be in 1..{self.d}")
        if not pairs:
            raise LabError("need at least one [src, dst] pair")
        info = self._pair_info(pairs, metric)
        tinfo = self._pair_info(test_pairs, metric) if test_pairs else []
        plans = [self._das_plan(p["cd"], p["cs"], p["m"], l, pos) for p in info]
        D = torch.cat([pl["sval"].cpu() - self._cached(p["dst"], "resid", l)[self._pos(p["cd"], pos)] for p, pl in zip(info, plans)]).float()  # [rows, d]
        g = torch.Generator().manual_seed(seed)
        dm_u = D.mean(0)
        dm_u = dm_u / (dm_u.norm() + 1e-30)

        def diffmeans_basis():
            if k == 1:
                return dm_u[:, None]
            _, S, Vh = torch.linalg.svd(D, full_matrices=False)
            r = min(k, int((S > 1e-5 * S.max()).sum()))
            M = torch.cat([Vh[:r].T, torch.randn(self.d, k - r, generator=g)], 1)
            return _orthonormal(M)
        A0 = torch.randn(self.d, k, generator=g)
        if init == "diffmeans":
            A0[:, 0] = dm_u * float(self.d) ** 0.5
        elif init != "random":
            raise LabError("init must be 'random' or 'diffmeans'")
        target = torch.tensor([p["m_src"] for p in info], dtype=torch.float32)
        curve = []
        with torch.inference_mode(False), torch.enable_grad(), arch.grad_kernels(self.arch):
            gp = [_clone_tree(p) for p in plans]  # inference tensors -> normal tensors (autograd cannot save the former)
            A = A0.clone().requires_grad_(True)
            opt = torch.optim.Adam([A], lr=lr)
            n = len(gp)
            for step in range(int(steps)):
                opt.zero_grad()
                Q = torch.linalg.qr(A).Q
                Qd = Q.detach().clone().requires_grad_(True)
                tot = 0.0
                for i in range(0, n, int(chunk)):
                    vals = self._plan_values(gp[i:i + int(chunk)], l, Qd)
                    loss = ((vals.float().cpu() - target[i:i + int(chunk)]) ** 2).sum() / n
                    loss.backward()
                    tot += float(loss.detach())
                Q.backward(Qd.grad)
                opt.step()
                if step % max(1, int(steps) // 10) == 0 or step == int(steps) - 1:
                    curve.append([step, round(tot, 4)])
            Qf = torch.linalg.qr(A.detach()).Q.clone()
        Qf = Qf.detach().clone()
        for i in range(k):
            self.dirs[f"{name}_{i}"] = {"vec": Qf[:, i].clone(), "layer": l, "site": "resid", "norm": 1.0, "how": f"das {name} col {i}",
                                        "pos": pos, "pairs": pairs}
        bases = {"das": Qf, "diffmeans": diffmeans_basis()}
        for r in range(int(n_random)):
            bases[f"random{r}"] = _orthonormal(torch.randn(self.d, k, generator=g))

        def summarize(infos):
            if not infos:
                return None
            rec = self._subspace_recovery(infos, l, pos, bases, exact)
            mean = lambda v: float(np.nanmean(v))
            rnd = [mean(rec[f"random{r}"]) for r in range(int(n_random))]
            den = sum(p["m_src"] - p["m_dst"] for p in infos)
            pooled = float(sum(r * (p["m_src"] - p["m_dst"]) for r, p in zip(rec["das"], infos)) / den) if abs(den) > 1e-6 else float("nan")
            return {"das": mean(rec["das"]), "das_pooled": pooled, "per_pair": [round(float(x), 3) for x in rec["das"]],
                    "diffmeans": mean(rec["diffmeans"]), "random": float(np.mean(rnd)) if rnd else None,
                    "random_std": float(np.std(rnd)) if rnd else None, "full_patch": mean(rec["full"]), "n_pairs": len(infos)}
        tr, te = summarize(info), summarize(tinfo)
        flags = [f"{w} recovery {x['das']:.2f} exceeds the full-patch ceiling {x['full_patch']:.2f}: the subspace steers the readout "
                 f"(it can write values src's residual never had) rather than carrying src's information" for w, x in
                 (("train", tr), ("test", te)) if x and x["das"] > x["full_patch"] + 0.1]
        path = self._save(Qf.numpy(), f"das_{name}")
        return {"name": name, "dirs": [f"{name}_{i}" for i in range(k)], "layer": l, "pos": pos, "dim": k, "init": init,
                "loss": "mean over pairs of (m_patched - m_src)^2", "loss_curve": curve, "train": tr, "test": te,
                "cos_diffmeans": float((Qf.T @ dm_u).norm()), "flags": flags,
                "reading": "recovery of das vs diffmeans/random at equal dim; test = held-out pairs (None if not given); "
                           "full_patch is the ceiling at this (layer, pos)", "array": path}
