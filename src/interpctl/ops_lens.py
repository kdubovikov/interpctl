"""Ops for lens_fit (tuned / Jacobian lens) and the kind= option of lens / dir_vocab.

A fitted lens is `self.lenses[kind] = {layer: tensor}`: tuned = [d, d+1] (A | b, applied as A h + b), jacobian = [d, d]
(J_l h). Both act on the residual after layer l, before the final norm, so the lens readout is
unembed(final_norm(map(h))) and the last layer is the identity. Fitted lenses are saved to <workdir>/lenses/<kind>.pt."""
from __future__ import annotations

import torch

KINDS = ("logit", "tuned", "jacobian")
DEFAULT_TEXTS = [
    "The capital of France is Paris, and the capital of Italy is Rome.",
    "She opened the door, looked at the empty room and slowly walked inside.",
    "In 1969 the first humans landed on the Moon and returned safely to Earth.",
    "To make the sauce, heat the oil, add the garlic and stir for two minutes.",
    "The committee voted to approve the budget after a long and heated debate.",
    "Water boils at one hundred degrees Celsius at sea level.",
    "def add(a, b):\n    return a + b\n\nprint(add(2, 3))",
    "My brother lives in Berlin and works as a software engineer at a small company.",
    "The river flows north through the valley before it reaches the sea.",
    "Please send the report to the team by Friday and copy the manager.",
    "Dogs are loyal animals, and many people keep them as pets at home.",
    "Once upon a time there was a king who had three sons and a great castle.",
]


class LensOps:
    """Mixin for Engine (uses _forward, _enc, _get_ctx, _logits, _dir from engine.py)."""

    @property
    def lenses(self) -> dict:
        """kind -> {layer: tensor} (cpu fp32); loaded from <workdir>/lenses/ on first use after a restart."""
        st = self.__dict__.get("_lenses")
        if st is None:
            st = self.__dict__["_lenses"] = {}
            for k in ("tuned", "jacobian"):
                p = self.workdir / "lenses" / f"{k}.pt"
                if p.exists():
                    st[k] = {int(l): t for l, t in torch.load(p, map_location="cpu", weights_only=True).items()}
        return st

    def _lens_get(self, kind: str) -> dict | None:
        """The fitted maps for kind (None for logit); LabError for unknown or unfitted kinds."""
        from .engine import LabError

        if kind not in KINDS:
            raise LabError(f"unknown lens kind {kind!r}; kinds: {list(KINDS)}")
        if kind == "logit":
            return None
        if kind not in self.lenses:
            raise LabError(f"lens {kind!r} is not fitted; run lens_fit kind={kind} first (fitted: {sorted(self.lenses)})")
        return self.lenses[kind]

    def _lens_map(self, kind: str, layer: int, x: torch.Tensor) -> torch.Tensor:
        """Apply the lens map of `kind` at `layer` to residual rows x [P, d] (identity for logit)."""
        M = self._lens_get(kind)
        if M is None:
            return x
        from .engine import LabError

        layer = int(layer) % self.L if int(layer) not in M else int(layer)
        if layer not in M:
            raise LabError(f"no {kind} map for layer {layer}; fitted layers: {sorted(M)}")
        T = M[layer].to(x.device, x.dtype)
        return x @ T[:, : self.d].T + (T[:, self.d] if T.shape[1] > self.d else 0)

    def _lens_dir(self, kind: str, layer, vec: torch.Tensor) -> torch.Tensor:
        """A residual direction pushed through the linear part of the lens at `layer` (identity for logit)."""
        from .engine import LabError

        M = self._lens_get(kind)
        if M is None:
            return vec
        if layer is None:
            raise LabError(f"dir_vocab kind={kind} needs layer= (the layer the direction lives at)")
        layer = int(layer) % self.L if int(layer) not in M else int(layer)
        if layer not in M:
            raise LabError(f"lens {kind!r} has no map for layer {layer}; layers: {sorted(M)}")
        return M[layer][:, : self.d].float() @ vec.float()

    def _lens_rows(self, dataset, n_prompts) -> list[list[int]]:
        from .engine import LabError

        if dataset is not None:
            rows = [list(self._ds_ctx(it)["ids"]) for it in self._ds(dataset)["items"]]
        else:
            rows = [self._enc(t) for t in DEFAULT_TEXTS]
        rows = [r[: min(len(r), 256)] for r in rows if len(r) >= 2][: int(n_prompts)]
        if not rows:
            raise LabError("no usable prompts (need at least 2 tokens each)")
        return rows

    def _lens_kl(self, h: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        """KL(final || lens) per row, h = lens-mapped residual [N, d], tgt = final log-probs [N, V]."""
        nm = self.arch.final_norm
        lp = torch.log_softmax(self._logits(nm(h.to(nm.weight.device, nm.weight.dtype))).float(), -1)
        tgt = tgt.to(lp.device)
        return (tgt.exp() * (tgt - lp)).sum(-1)

    def op_lens_fit(self, kind: str = "tuned", dataset: str | None = None, n_prompts: int = 32, steps: int = 100,
                    lr: float = 1e-3, n_probes: int | None = None, seed: int = 0):
        """Fit a per-layer lens and cache it (self.lenses[kind], saved under the workdir). tuned: affine translator
        A h + b per layer, identity init, trained with Adam to match the final-layer next-token distribution (KL); the
        last 20% of the prompts are held out. jacobian: J_l = mean of d h_final^{t'} / d h_l^t over t' >= t, estimated
        from vector-Jacobian products along orthonormal probes per prompt. n_probes=None (default) uses all d basis
        directions, so J_l is exact for the prompts (cost: d backward passes per prompt); n_probes < d is an unbiased
        but noisy estimate (relative error about sqrt(d / (prompts x probes)); "estimate": true, "verify": "path_sweep"). Prompts: the dataset's contexts, else a small built-in text set. Returns
        {"kind", "layers", "n_prompts", "n_tokens", "per_layer": [layer, kl_fit, kl_logit(control), top1_fit,
        top1_logit] on held-out tokens, ...}; kl_logit is the identity (logit) lens on the same tokens."""
        from .engine import LabError

        if kind not in ("tuned", "jacobian"):
            raise LabError(f"lens_fit kind must be 'tuned' or 'jacobian', got {kind!r}")
        rows = self._lens_rows(dataset, n_prompts)
        Ls = list(range(self.L - 1))
        g = torch.Generator().manual_seed(int(seed))
        if kind == "tuned":
            maps, extra = self._fit_tuned(rows, Ls, int(steps), float(lr), g)
        else:
            maps, extra = self._fit_jacobian(rows, Ls, self.d if n_probes is None else min(int(n_probes), self.d), g)
        eye = torch.eye(self.d)
        maps[self.L - 1] = torch.cat([eye, torch.zeros(self.d, 1)], 1) if kind == "tuned" else eye
        self.lenses[kind] = maps
        (self.workdir / "lenses").mkdir(parents=True, exist_ok=True)
        torch.save(maps, self.workdir / "lenses" / f"{kind}.pt")
        ev = self._lens_eval(kind, rows, Ls)
        out = {"kind": kind, "layers": Ls, "n_prompts": len(rows), "n_tokens": sum(len(r) for r in rows),
               "cols": ["layer", "kl_fit", "kl_logit", "top1_fit", "top1_logit"], "per_layer": ev["rows"],
               "eval": ev["split"], "control": "kl_logit / top1_logit: identity (logit) lens on the same tokens", **extra}
        if kind == "jacobian" and not extra["exact"]:
            out.update({"estimate": True, "verify": "lens_fit kind=jacobian with n_probes=None (exact)"})
        return out

    def _states(self, rows, Ls):
        """Per layer residuals [N, d] and final log-probs [N, V] over all positions of all rows (plain tensors)."""
        H = {l: [] for l in Ls}
        T = []
        for r in rows:
            lp, got = self._forward([r], [[]], capture={"resid": Ls}, lp_pos=[list(range(len(r)))])
            T.append(lp[0].clone())
            for l in Ls:
                H[l].append(got["resid"][l][0].clone())
        return {l: torch.cat(v) for l, v in H.items()}, torch.cat(T)

    def _fit_tuned(self, rows, Ls, steps, lr, g):
        n_hold = max(1, len(rows) // 5) if len(rows) > 1 else 0
        train = rows[: len(rows) - n_hold] or rows
        with torch.inference_mode(False), torch.enable_grad():
            H, tgt = self._states(train, Ls)
            maps = {}
            tgt = tgt.to(self.device)  # once: [N, V] is large at real vocab sizes
            for l in Ls:
                A = torch.eye(self.d, device=self.device, requires_grad=True)
                b = torch.zeros(self.d, device=self.device, requires_grad=True)
                opt = torch.optim.Adam([A, b], lr=lr)
                h = H[l].to(self.device)
                for _ in range(steps):
                    opt.zero_grad()
                    self._lens_kl(h @ A.T + b, tgt).mean().backward()
                    opt.step()
                maps[l] = torch.cat([A.detach(), b.detach()[:, None]], 1).cpu()
        return maps, {"steps": steps, "lr": lr, "n_train_prompts": len(train)}

    def _fit_jacobian(self, rows, Ls, n_probes, g):
        pairs = 0
        from . import arch, nnrun  # RWKV-7: fla's chunk kernel under autograd (the exact fused kernel has no backward), as atp

        with torch.inference_mode(False), torch.enable_grad(), arch.grad_kernels(self.arch):
            acc = {l: torch.zeros(self.d, self.d) for l in Ls}
            for r in rows:
                ids = torch.tensor([r], device=self.device)
                outs = {}
                prog = nnrun.Prog(self)  # every layer's output keeps its graph; the embedding output is a fresh gradient leaf
                for l in range(self.L):
                    prog.on_output(self.layers[l], nnrun.store(outs, l))
                prog.on_output(self.arch.embed, nnrun.fresh_leaf)
                nnrun.forward(self, prog, input_ids=ids, attention_mask=torch.ones_like(ids))
                hf_ = outs[self.L - 1]
                n = len(r)
                # orthonormal probes (columns of Q); all d of them give sum_i q_i q_i^T J = J exactly, fewer are scaled
                # by d / n_probes so the estimate stays unbiased
                Q = torch.eye(self.d) if n_probes >= self.d else torch.linalg.qr(torch.randn(self.d, n_probes, generator=g))[0]
                scale = self.d / Q.shape[1]
                for i in range(Q.shape[1]):
                    v = Q[:, i].to(self.device, hf_.dtype)
                    s = (hf_[0] @ v).sum()
                    gr = torch.autograd.grad(s, [outs[l] for l in Ls], retain_graph=True)
                    for l, gl in zip(Ls, gr):
                        acc[l] += scale * torch.outer(Q[:, i], gl[0].sum(0).float().cpu())  # v (J^T v)^T, summed over t
                    del gr
                pairs += n * (n + 1) // 2
        # acc holds the sum over prompts of sum_{t <= t'} J_{t',t}; divide by the number of (t, t') pairs
        maps = {l: (acc[l] / pairs).clone() for l in Ls}
        return maps, {"n_samples": len(rows) * n_probes, "n_probes": n_probes, "exact": n_probes >= self.d,
                      "n_pairs": pairs}

    def _lens_eval(self, kind, rows, Ls):
        """Held-out (last 20% of prompts for tuned; all prompts for jacobian) KL and top-1 agreement, fit vs logit."""
        hold = rows[len(rows) - max(1, len(rows) // 5):] if kind == "tuned" and len(rows) > 1 else rows
        split = "held-out" if hold is not rows else "train (no held-out split)"
        H, tgt = self._states(hold, Ls)
        tgt = tgt.to(self.device)
        nm = self.arch.final_norm
        res = []
        for l in Ls:
            h = H[l].to(self.device)
            row = [l]
            ks, t1 = [], []
            for kd in (kind, "logit"):
                x = self._lens_map(kd, l, h)
                ks.append(round(float(self._lens_kl(x, tgt).mean()), 4))
                lg = self._logits(nm(x.to(nm.weight.dtype))).float()
                t1.append(round(float((lg.argmax(-1) == tgt.argmax(-1)).float().mean()), 4))
            res.append(row + ks + t1)
        return {"rows": res, "split": split}

    def _jlens_vec(self, token: str, layer: int):
        """Row of W_U J_l for a token: the residual direction at `layer` whose dot product is the token's J-lens logit."""
        M = self._lens_get("jacobian")
        from .engine import LabError

        ids = self._enc(token)
        if len(ids) != 1:
            raise LabError(f"token {token!r} must encode to exactly one token, got {len(ids)}")
        t = ids[0]
        return M[int(layer)].float().T @ self.W_U[t].float().cpu()

    def op_dir_jlens(self, name: str, token: str, layer: int):
        """Save the J-lens vector of a token at a layer (row of W_U J_l, so logit = vec . h) as a `kind: dir` entry that
        steer uses unchanged. Needs lens_fit kind=jacobian."""
        from .engine import LabError

        M = self._lens_get("jacobian")
        layer = int(layer) % self.L if int(layer) not in M else int(layer)
        if layer not in M:
            raise LabError(f"no jacobian map for layer {layer}; layers: {sorted(M)}")
        vec = self._jlens_vec(token, layer)
        self.dirs[name] = {"vec": vec, "layer": int(layer), "site": "resid", "kind": "dir", "norm": float(vec.norm()),
                           "how": f"dir_jlens token={token!r} layer={layer}"}
        return {"name": name, "norm": float(vec.norm()), "layer": int(layer)}
