"""Ops for eraser_fit (LEACE) and ablate mode=leace."""
from __future__ import annotations

import numpy as np
import torch

from .ops_subspace import _fit_logreg


def leace_apply(x: torch.Tensor, e: dict) -> torch.Tensor:
    """x' = x - (x - mean) R L^T for rows of x [n, d] (e = an eraser entry: mean [d], L [d, r], R [d, r])."""
    x = x.float()
    mu, L, R = (e[k].to(x.device).float() for k in ("mean", "L", "R"))
    return x - ((x - mu) @ R) @ L.T


class EraseOps:
    """Mixin for Engine: LEACE concept erasure (Belrose et al. 2023) for a binary label."""

    @staticmethod
    def _leace_fit(X: torch.Tensor, y: torch.Tensor, ridge: float) -> dict:
        """Binary LEACE on X [n, d] (float64) with label y in {0, 1}. With delta = mu1 - mu0 and covariance S
        (+ ridge * mean-variance * I), the whitened cross-covariance is rank one and the eraser is the oblique projector
        x' = x - delta (delta^T S^-1 (x - mu)) / (delta^T S^-1 delta): it zeroes Cov(x', y) exactly (for the same S)."""
        mu = X.mean(0)
        Xc = X - mu
        delta = X[y > 0.5].mean(0) - X[y < 0.5].mean(0)
        S = Xc.T @ Xc / len(X)
        S = S + ridge * float(S.diagonal().mean() or 1.0) * torch.eye(X.shape[1], dtype=X.dtype)
        a = torch.linalg.solve(S, delta)
        den = float(delta @ a)
        if not den > 1e-12:  # also catches NaN
            from .engine import LabError

            raise LabError("the two classes have the same mean here: there is no linear label information to erase")
        a = a / den
        return {"mean": mu.float(), "L": delta[:, None].float(), "R": a[:, None].float(), "delta": delta.float()}

    @staticmethod
    def _probe_acc(Xtr, ytr, Xte, yte) -> float:
        mu = Xtr.mean(0)
        sc = float(((Xtr - mu) ** 2).mean().sqrt()) or 1.0
        w, b = _fit_logreg((Xtr - mu) / sc, ytr, 1.0)
        w = w / sc
        s = Xte @ w + (b - float(mu @ w))
        return float(((s > 0) == (yte > 0.5)).double().mean())

    def op_eraser_fit(self, name: str, pos_ctxs: list, neg_ctxs: list, layer: int, pos="decision", site: str = "resid",
                      ridge: float = 1e-3, seed: int = 0):
        """LEACE eraser for the binary label (positive class = pos_ctxs) at (layer, pos): the least-squares affine map
        that removes ALL linear information about the label from the residual (Belrose et al. 2023), stored as
        self.dirs[name] with kind='eraser' (mean, factors L R: x' = x - (x-mean) R L^T, rank 1 for a binary label; the
        companion direction <name>_delta = difference of class means is saved as kind 'dir'). Every position of `pos` in
        every context is one sample; ridge (relative to the mean feature variance) regularises the covariance, so
        erasure is exact up to it (d >> n makes the covariance singular: keep ridge > 0).
        Use it with ablate mode=leace eraser=<name> (applied at that layer and positions, per call). Returns `rank`,
        mean squared change of the residual, and a probe's accuracy on HELD-OUT contexts before and after erasure (the
        eraser and the probe are fit on the same training contexts; expected near chance after; small held-out sets are noisy, use many contexts). Control: the same
        numbers for an eraser fit on shuffled labels (probe accuracy should stay high: erasing a random label removes
        nothing about the real one).
        Persistent form (approximation, NOT exact): weights_edit / edit_* project_out of <name>_delta on the writers
        below the layer removes the class-mean direction only; LEACE is an oblique affine projector (it also subtracts
        the mean shift and corrects for covariance), so the edited model differs from ablate mode=leace."""
        from .engine import LabError

        if site != "resid":
            raise LabError("eraser_fit works on site 'resid'")
        if set(pos_ctxs) & set(neg_ctxs):
            raise LabError("a context is in both pos_ctxs and neg_ctxs")
        pos_ctxs, neg_ctxs = list(dict.fromkeys(pos_ctxs)), list(dict.fromkeys(neg_ctxs))
        if len(pos_ctxs) < 2 or len(neg_ctxs) < 2:
            raise LabError("need at least 2 contexts per class (one is held out for the probe check)")
        names = pos_ctxs + neg_ctxs
        l = int(layer)
        per = {n: self._cached(n, site, l)[self._pos(self._get_ctx(n), pos)].double() for n in names}
        label = {n: 1.0 if n in pos_ctxs else 0.0 for n in names}

        def stack(ns, lab):
            return (torch.cat([per[n] for n in ns]),
                    torch.cat([torch.full((len(per[n]),), lab[n], dtype=torch.float64) for n in ns]))
        X, y = stack(names, label)
        e = self._leace_fit(X, y, ridge)
        # held-out check: every third context of each class is held out; eraser and probe see only the rest
        rng = np.random.RandomState(seed)
        held = []
        for ns in (pos_ctxs, neg_ctxs):
            order = rng.permutation(len(ns))
            held += [ns[i] for i in order[: max(1, len(ns) // 3)]]
        train = [n for n in names if n not in held]
        Xtr, ytr = stack(train, label)
        Xte, yte = stack(held, label)

        def check(lab):
            ytr_ = stack(train, lab)[1]
            et = self._leace_fit(Xtr, ytr_, ridge)
            f = lambda Z: leace_apply(Z, et).double()  # noqa: E731
            return (self._probe_acc(Xtr, ytr, Xte, yte), self._probe_acc(f(Xtr), ytr, f(Xte), yte))
        before, after = check(label)
        # a binary eraser is the same for y and 1-y, so the shuffle must differ from the labels AND their complement
        rs = np.random.RandomState(seed + 1)
        real = np.array([label[n] for n in train])
        ctrl = None
        for _ in range(200):
            perm = rs.permutation(len(names))
            shuf = {n: label[names[perm[i]]] for i, n in enumerate(names)}
            s_tr = np.array([shuf[n] for n in train])
            if 0 < s_tr.sum() < len(s_tr) and not (np.array_equal(s_tr, real) or np.array_equal(s_tr, 1 - real)):
                et = self._leace_fit(Xtr, stack(train, shuf)[1], ridge)
                f = lambda Z: leace_apply(Z, et).double()  # noqa: E731
                ctrl = {"probe_heldout_acc_after": self._probe_acc(f(Xtr), ytr, f(Xte), yte)}
                break
        Xe = leace_apply(X, e).double()
        msd = float(((Xe - X) ** 2).sum(1).mean())
        rel = msd / float(((X - X.mean(0)) ** 2).sum(1).mean() or 1.0)
        rank = int(torch.linalg.matrix_rank(e["L"]))
        self.dirs[name] = {"kind": "eraser", "vec": e["delta"].clone(), "mean": e["mean"], "L": e["L"], "R": e["R"], "rank": rank,
                           "layer": l, "site": site, "norm": float(e["delta"].norm()), "how": f"eraser_fit LEACE layer {l} pos {pos}",
                           "pos_ctxs": pos_ctxs, "neg_ctxs": neg_ctxs, "ridge": ridge}
        self.dirs[name + "_delta"] = {"kind": "dir", "vec": e["delta"].clone(), "layer": l, "site": site, "norm": float(e["delta"].norm()),
                                      "how": f"class-mean difference of eraser {name}"}
        return {"name": name, "layer": l, "rank": rank, "delta_dir": name + "_delta",
                "n": {"pos_ctxs": len(pos_ctxs), "neg_ctxs": len(neg_ctxs), "samples": int(len(y))},
                "heldout_ctxs": held, "probe_heldout_acc_before": before, "probe_heldout_acc_after": after,
                "msd": msd, "msd_relative": rel,
                "control_shuffled_labels": ctrl,
                "control_note": None if ctrl else "shuffled-label control unavailable (too few training contexts for a distinct labelling)",
                "note": "persistent form via project_out of delta_dir is an approximation, not exact (see help)"}
