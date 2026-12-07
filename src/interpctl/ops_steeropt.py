"""Ops for dir_optimize (optimised steering vectors) and dir_show."""
from __future__ import annotations

import json

import numpy as np
import torch


class SteerOptOps:
    """Mixin for Engine (see engine.py for helpers: _pos, _pad, _ds_resolve, _ds_values, _dir, ...)."""

    def op_dir_show(self, name: str, vector: bool = False):
        """Metadata of a stored entry in the named store: kind (dir | subspace | eraser; entries saved before kinds existed
        read as dir), how, layer, norm and every other scalar / string / list field. Tensors are summarised as their shape
        (and norm) unless vector=true, which adds the raw numbers (a vector as a list, a matrix as nested lists)."""
        from .engine import LabError

        if name not in self.dirs:
            raise LabError(f"unknown direction {name!r}; have {sorted(self.dirs)}")
        e = self.dirs[name]
        out = {"name": name, "kind": e.get("kind", "dir")}
        for k, v in e.items():
            if k == "kind":
                continue
            if torch.is_tensor(v):
                out[k] = {"shape": list(v.shape), "norm": float(v.float().norm())}
                if vector:
                    out[k]["values"] = v.float().tolist()
            else:
                out[k] = v
        return out

    def _so_item_value(self, c: dict, m: dict, v: torch.Tensor, layer: int, pos):
        """Differentiable metric value of one item with v added at (layer, pos): contrast (single or multi token
        candidates, logsumexp / max pooling) or probe. Must run with grad enabled."""
        from .engine import LabError

        ps = self._pos(c, pos)  # a list: a tensor made under call()'s inference_mode cannot index grad tensors
        cap = {}
        from . import nnrun

        def steer(o):
            h = nnrun.act(o).clone()
            h[:, ps] = h[:, ps] + v.to(h.dtype)
            return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
        if m["kind"] == "probe" and int(m["layer"]) < layer:
            raise LabError(f"probe metric reads layer {m['layer']}, before the steered layer {layer}: no effect")
        prog = nnrun.Prog(self)
        prog.on_output(self.layers[layer], steer)
        if m["kind"] == "probe":
            prog.on_output(self.layers[int(m["layer"])], nnrun.store(cap, "h"))  # after the steer: sees it
        try:
            if m["kind"] == "probe":
                ids, mask = self._pad([list(c["ids"])])
                nnrun.forward(self, prog, input_ids=ids, attention_mask=mask)
                pv = self._dir(m["probe"]).to(self.device).float()
                return cap["h"][0, self._pos(c, m.get("pos", "decision"))].float().mean(0) @ (pv / pv.norm())
            if m["kind"] != "contrast":
                raise LabError(f"dir_optimize supports contrast and probe metrics, got kind {m['kind']!r}")
            rows, lpp, reads = self._ds_contrast_plan(c, m)
            ids, mask = self._pad(rows)
            hs = nnrun.forward(self, prog, input_ids=ids, attention_mask=mask)["last_hidden_state"]
            lps = [torch.log_softmax(self._logits(hs[q, p]).float(), -1) for q, p in enumerate(lpp)]
            sums = {}
            for q, j, tok, side, ci in reads:
                sums[(side, ci)] = sums.get((side, ci), 0.0) + lps[q][j, tok]

            def pool(side):
                xs = torch.stack([sums[(side, i)] for i in range(len(m[side]))])
                return xs.max() if m["pool"] == "max" else torch.logsumexp(xs, 0)
            return pool("a") - pool("b")
        finally:
            self.n_forward += 1

    def op_dir_optimize(self, name: str, dataset: str, layer: int, metric=None, pos="all", goal: str = "max", steps: int = 100,
                        lr: float | None = None, norm: float | None = None, seed: int = 0, heldout: float = 0.3):
        """Learn a vector v with ||v|| = norm (parametrised as norm * w/||w||; the best iterate, the start included, is kept) that, added to the
        residual stream after `layer` at positions `pos` (default all) of every item, moves `metric` toward goal=max|min on the
        dataset's TRAIN items; saves it as kind=dir <name> (usable anywhere a direction is: steer ivs, dir_cos, dir_vocab).
        Difference from `das`: das finds the subspace that CARRIES a variable (interchange between runs); dir_optimize
        finds a vector to ADD that pushes behaviour; it says nothing about what the model uses.
        Split: whole dataset groups (as probe_train folds): a seeded `heldout` fraction of the groups (at least one, at least
        one kept for training) is held out; needs >= 2 groups. metric: contrast or probe spec / name (default: the dataset's).
        Start: the first-order best direction (gradient at v=0); norm default = mean residual norm at (layer, pos) over train
        items; lr default = norm / 20. Cost: steps x (train items) forward+backward passes.
        Returns {train, heldout: {base, steered, shift, random_shift, n}, ...}: shifts are exact dataset-path measurements of
        the metric (steered - unsteered mean) for the learned vector and for a random direction of equal norm (seeded), on
        train and held-out items; `beats_random_heldout`; loss {first, final, improved}. "verify": "edit_eval" (steer ivs with
        this dir on a fresh dataset). Never trust train shift alone: an optimiser can find adversarial vectors."""
        from .engine import LabError

        if goal not in ("max", "min"):
            raise LabError("goal must be 'max' or 'min'")
        layer = int(layer)
        if not 0 <= layer < self.L:
            raise LabError(f"layer {layer} outside 0..{self.L - 1}")
        if not name:
            raise LabError("name is empty")
        ds = self._ds(dataset)
        items = ds["items"]
        gl = list(dict.fromkeys(it["group"] for it in items))
        if len(gl) < 2:
            raise LabError("need at least 2 groups in the dataset for a held-out split")
        rng = np.random.RandomState(seed)
        nh = min(len(gl) - 1, max(1, int(round(float(heldout) * len(gl)))))
        held_g = {gl[i] for i in rng.permutation(len(gl))[:nh]}
        tr = [k for k, it in enumerate(items) if it["group"] not in held_g]
        te = [k for k, it in enumerate(items) if it["group"] in held_g]
        specs = [self._ds_resolve(ds, it, self._ds_ctx(it), metric) for it in items]
        for k in tr:
            if specs[k]["kind"] not in ("contrast", "probe"):
                raise LabError(f"dir_optimize supports contrast and probe metrics, item {k} has kind {specs[k]['kind']!r}")
        sign = 1.0 if goal == "max" else -1.0
        if norm is None:
            norm = float(np.mean([self._cached(items[k]["ctx"], "resid", layer)[self._pos(self._ds_ctx(items[k]), pos)].norm(dim=-1).mean()
                                  for k in tr]))
        norm = float(norm)
        if not norm > 0:
            raise LabError("norm must be > 0")
        lr = float(lr) if lr is not None else norm / 20
        g = torch.Generator().manual_seed(int(seed))

        def rand_unit():
            r = torch.randn(self.d, generator=g)
            return r / r.norm()
        hist = []
        from . import arch  # RWKV-7: fla's chunk kernel under autograd (the exact fused kernel has no backward), as atp

        with torch.inference_mode(False), torch.enable_grad(), arch.grad_kernels(self.arch):
            def objective(v):
                return sum(self._so_item_value(self._ds_ctx(items[k]), specs[k], v, layer, pos) for k in tr) / len(tr)
            v0 = torch.zeros(self.d, device=self.device, requires_grad=True)
            f0 = objective(v0)
            f0.backward()
            gr = v0.grad.detach().float()
            init = (sign * gr / gr.norm()).cpu() if float(gr.norm()) > 1e-12 else rand_unit()
            # v = norm * w/||w||: Adam on w sees the tangential gradient, so an optimum on the sphere is a fixed point
            w = (init * norm).to(self.device).clone().requires_grad_(True)
            opt = torch.optim.Adam([w], lr=lr)
            vecs = []
            for _ in range(int(steps)):
                opt.zero_grad()
                vv = norm * w / w.norm()
                f = objective(vv)
                (-sign * f).backward()
                hist.append(float(f.detach()))
                vecs.append(vv.detach().float().cpu().clone())
                opt.step()
            v = (norm * w / w.norm()).detach()
            vecs.append(v.float().cpu().clone())
            hist.append(float(objective(v)))
            first = hist[0]
            best = max(range(len(hist)), key=lambda i: sign * hist[i])  # never return an iterate worse than the start
            final = hist[best]
            v = vecs[best].to(self.device)
        vec = v.detach().float().cpu().clone()
        rnd = rand_unit() * norm

        def shifts(u):
            iv = [{"kind": "steer", "dir": u.tolist(), "layer": layer, "pos": pos, "unit": False}]
            vals, _ = self._ds_values(dataset, metric, iv)
            return vals

        base, _ = self._ds_values(dataset, metric, None)
        sv, rv = shifts(vec), shifts(rnd)

        def block(idx, a, b):
            ok = [k for k in idx if base[k] is not None and a[k] is not None and b[k] is not None]
            if not ok:
                return {"n": 0, "base": None, "steered": None, "shift": None, "random_shift": None}
            bm = float(np.mean([base[k] for k in ok]))
            return {"n": len(ok), "base": bm, "steered": float(np.mean([a[k] for k in ok])), "shift": float(np.mean([a[k] - base[k] for k in ok])),
                    "random_shift": float(np.mean([b[k] - base[k] for k in ok]))}
        trb, heb = block(tr, sv, rv), block(te, sv, rv)
        beats = None if heb["shift"] is None else bool(sign * heb["shift"] > sign * heb["random_shift"])
        msum = self._ds_metric_summary(ds, metric)
        mtxt = json.dumps(msum, sort_keys=True, default=str)
        mtxt = mtxt if len(mtxt) <= 160 else mtxt[:157] + "..."
        self.dirs[name] = {"vec": vec, "kind": "dir", "layer": layer, "site": "resid", "norm": float(vec.norm()),
                           "how": f"dir_optimize dataset={dataset} layer={layer} pos={pos} goal={goal} steps={steps} lr={lr:g} seed={seed} metric={mtxt}",
                           "dataset": dataset, "metric": msum, "goal": goal, "pos": pos, "steps": int(steps), "lr": lr, "seed": int(seed),
                           "train_groups": sorted(set(items[k]["group"] for k in tr)), "heldout_groups": sorted(held_g)}
        return {"name": name, "kind": "dir", "layer": layer, "norm": float(vec.norm()), "goal": goal, "lr": lr, "steps": int(steps),
                "n_train": len(tr), "n_heldout": len(te), "train": trb, "heldout": heb, "beats_random_heldout": beats,
                "loss": {"first": first, "final": final, "improved": bool(sign * final > sign * first)},
                "heldout_groups": sorted(held_g), "verify": "edit_eval",
                "note": "dir_optimize finds a vector to ADD that pushes behaviour; das finds the subspace that carries a variable. "
                        "Read the held-out shift against random_shift (same norm); verify on fresh items with edit_eval."}
