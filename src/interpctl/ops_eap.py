"""Ops for edge attribution (atp site=edge) and integrated-gradient node attribution (atp method=ig).
Engine hook: op_atp dispatches here via _eap_atp."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from . import arch, nnrun

IG_CHUNK = 8  # senders (or units) per batched forward in the IG runs


class EapOps:
    """Mixin for Engine (helpers from engine.py: _pos, _map_pos, _cached, _metric, _readout_plan, _pad, _logits, ...;
    sender/receiver parsing from ops_paths.py)."""

    # ------------------------------------------------------------------ perturbed forward + gradient
    def _eap_grads(self, cd, m, pts):
        """Gradient of the metric on context `cd` w.r.t. additive perturbations, all in one forward + backward.
        pts: list of dicts {kind, l, idx, pos (LongTensor of positions), val [n, P, dim]}; n copies of the context run as
        n batch groups, copy i perturbed by val[:, i]. kinds: q | k | v (idx = head | kv group; val in pre-norm
        residual space, read through the layer's input norm, as path_patch receivers), mlp_in (idx 0, residual space),
        logits (idx 0, final residual), head (idx = head, val [n, P, head_dim]: o_proj input), resid | attn | mlp (idx 0,
        val [n, P, d_model]: the site's output). Returns one float32 cpu tensor [n, P, dim] per point (zeros if the
        point cannot affect the metric)."""
        n = pts[0]["val"].shape[0]
        nrow = 1 if "probe" in m else len(self._readout_plan(cd, m)[0])
        hd = self.hd
        xs = {}
        prog = nnrun.Prog(self)  # the perturbations of the one forward, in forward order; the gradient is taken after it
        with torch.inference_mode(False), torch.enable_grad(), arch.grad_kernels(self.arch):
            leaves = [p["val"].detach().clone().to(self.device).float().requires_grad_(True) for p in pts]

            def rows_of(leaf, dtype):
                return leaf.repeat_interleave(nrow, 0).to(dtype)

            def qkv(pt, leaf):
                l, i, p = pt["l"], pt["idx"], pt["pos"].clone().to(self.device)
                sl = slice(i * hd, (i + 1) * hd)
                proj = getattr(self.layers[l].self_attn, pt["kind"] + "_proj")

                def fn(out):
                    ln, x = self.layers[l].input_layernorm, xs[l][:, p]
                    dx = ln.forward(x + rows_of(leaf, x.dtype)) - ln.forward(x)  # (module's own forward: no hooks / tracing re-entry)
                    out = out.clone()
                    out[:, p, sl] = out[:, p, sl] + F.linear(dx, proj.weight[sl]).to(out.dtype)
                    return out
                return fn

            def mlp_in(pt, leaf):
                p = pt["pos"].clone().to(self.device)

                def fn(x):
                    x = x.clone()
                    x[:, p] = x[:, p] + rows_of(leaf, x.dtype)
                    return x
                return fn

            def add_out(pt, leaf):
                p = pt["pos"].clone().to(self.device)

                def fn(o):
                    h = nnrun.act(o).clone()
                    h[:, p] = h[:, p] + rows_of(leaf, h.dtype)
                    return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
                return fn

            def head(pt, leaf):
                p, i = pt["pos"].clone().to(self.device), pt["idx"]

                def fn(z):
                    z = z.clone()
                    z[:, p, i * hd:(i + 1) * hd] = z[:, p, i * hd:(i + 1) * hd] + rows_of(leaf, z.dtype)
                    return z
                return fn
            for l in sorted({p["l"] for p in pts if p["kind"] in ("q", "k", "v")}):
                prog.on_input(self.layers[l].input_layernorm, nnrun.store(xs, l, tensor=lambda z: z))  # the residual layer l's attention reads
            for pt, leaf in zip(pts, leaves):
                k, l = pt["kind"], pt["l"]
                lay = self.layers[l] if k != "logits" else self.layers[self.L - 1]
                if k in ("q", "k", "v"):
                    prog.on_output(getattr(lay.self_attn, k + "_proj"), qkv(pt, leaf))
                elif k == "mlp_in":
                    prog.on_input(lay.post_attention_layernorm, mlp_in(pt, leaf))
                elif k == "logits":
                    prog.on_output(lay, add_out(pt, leaf))
                elif k == "head":
                    prog.on_input(lay.self_attn.o_proj, head(pt, leaf))
                else:
                    prog.on_output({"resid": lay, "attn": lay.self_attn, "mlp": lay.mlp}[k], add_out(pt, leaf))
            if "probe" in m:
                v = self._dir(m["probe"]).to(self.device)
                v = v / v.norm()
                lay, pp = int(m["layer"]), torch.tensor(self._pos(cd, m.get("pos", "decision")), device=self.device)
                cap = {}
                prog.on_output(self.layers[lay], nnrun.store(cap, "h"))
                ids, mask = self._pad([cd["ids"]] * n)
                nnrun.forward(self, prog, input_ids=ids, attention_mask=mask)
                val = (cap["h"][:, pp].float().mean(1) @ v.float()).sum()
            else:
                rows, pos_r, reads = self._readout_plan(cd, m)
                ids, mask = self._pad(rows * n)
                hs = nnrun.forward(self, prog, input_ids=ids, attention_mask=mask)["last_hidden_state"]
                lps = [torch.log_softmax(self._logits(hs[q, pp]).float(), -1) for q, pp in enumerate(pos_r * n)]
                val = sum(sg * lps[c * nrow + q][i, t] for c in range(n) for q, i, t, sg in reads)
            gs = torch.autograd.grad(val, leaves, allow_unused=True) if val.requires_grad else [None] * len(leaves)
        self.n_forward += 1
        return [torch.zeros_like(lf).cpu() if g is None else g.detach().float().cpu() for g, lf in zip(gs, leaves)]

    # ------------------------------------------------------------------ edge graph
    def _eap_check_arch(self):
        from .engine import LabError

        if hasattr(self.layers[0], "pre_feedforward_layernorm"):
            raise LabError("edge attribution does not support sandwich-norm models (Gemma 2): the sender delta is not "
                           "additive in the residual stream there")

    def _eap_senders(self, senders, layers):
        """Sender tuples (site, layer, head): 'embed' (layer -1), 'head', 'mlp'. Default: embeddings, every head and MLP
        (layers=[lo,hi] restricts heads and MLPs, and drops the embedding)."""
        from .engine import LabError

        if senders is None:
            lo, hi = (int(layers[0]), int(layers[1])) if layers else (0, self.L)
            return ([] if layers else [("embed", -1, None)]) + [("head", l, h) for l in range(lo, hi) for h in range(self.H)] \
                + [("mlp", l, None) for l in range(lo, hi)]
        if layers:
            raise LabError("layers=[lo,hi] only applies to the default sender set, not an explicit list")
        emb = [s for s in senders if s in ("embed", ["embed"])]
        rest = [s for s in senders if s not in ("embed", ["embed"])]
        return ([("embed", -1, None)] if emb else []) + (self._pp_senders(rest) if rest else [])

    def _eap_receivers(self, receivers, m):
        """Receiver tuples as in path_patch: (q|k|v, layer, head | kv group), (mlp, layer, 0), (logits, L, 0)."""
        g = self.H // self.hf.config.num_key_value_heads
        if receivers is None:
            R = [("q", l, h) for l in range(self.L) for h in range(self.H)]
            R += [(k, l, j) for l in range(self.L) for k in ("k", "v") for j in range(self.H // g)]
            R += [("mlp", l, 0) for l in range(self.L)]
            if "probe" not in m and not m.get("suffix"):
                R.append(("logits", self.L, 0))
        else:
            R = self._pp_receivers(receivers)
        return R

    @staticmethod
    def _eap_valid(s, r, L):
        """Can sender s reach receiver r (same layer rules as path_patch)?"""
        if r[0] == "logits":
            return True
        if r[0] == "mlp":
            return s[1] <= r[1] if s[0] == "head" else s[1] < r[1]
        return s[1] < r[1]

    def _eap_deltas(self, cs, cd, S, sender_pos):
        """Residual-space delta (src - dst) of every sender at the dst positions: [S, T, d_model] (zero outside
        sender_pos), plus the positions."""
        dpos = self._pos(cd, sender_pos)
        spos = self._map_pos(cd, cs, dpos, sender_pos)
        T, d = len(cd["ids"]), self.hf.config.hidden_size
        out = torch.zeros(len(S), T, d)
        W = {l: self.layers[l].self_attn.o_proj.weight.detach().float().cpu() for l in {s[1] for s in S if s[0] == "head"}}
        emb = None
        for i, (site, l, h) in enumerate(S):
            if site == "head":
                dz = self._cached(cs["name"], "head", l)[spos][:, h] - self._cached(cd["name"], "head", l)[dpos][:, h]
                out[i, dpos] = dz @ W[l][:, h * self.hd:(h + 1) * self.hd].T
            elif site == "mlp":
                out[i, dpos] = self._cached(cs["name"], "mlp", l)[spos] - self._cached(cd["name"], "mlp", l)[dpos]
            else:
                if emb is None:
                    E = self.hf.model.embed_tokens.weight.detach().float().cpu()
                    emb = E[torch.tensor(cs["ids"])[spos]] - E[torch.tensor(cd["ids"])[dpos]]
                out[i, dpos] = emb
        return out, dpos

    # ------------------------------------------------------------------ ops (called from op_atp)
    def _eap_atp(self, src, dst, site, method, pos, metric, top, ig_steps, senders, receivers, layers, sender_pos,
                 receiver_pos, kv_pos):
        from .engine import LabError

        self._need("edges", "atp site=edge / method=ig")
        if method not in ("grad", "ig"):
            raise LabError("method: 'grad' | 'ig'")
        if int(ig_steps) < 1:
            raise LabError("ig_steps must be >= 1")
        if site == "edge":
            return self._eap_edges(src, dst, method, metric, top, int(ig_steps), senders, receivers, layers, sender_pos,
                                   receiver_pos, kv_pos)
        if site not in ("head", "resid", "attn", "mlp"):
            raise LabError(f"atp site: 'head' | 'resid' | 'attn' | 'mlp' | 'edge', got {site!r}")
        return self._eap_nodes(src, dst, site, metric, pos, top, int(ig_steps))

    def _eap_edges(self, src, dst, method, metric, top, steps, senders, receivers, layers, sender_pos, receiver_pos,
                   kv_pos):
        """Edge attribution: score[s, r] = first-order (grad) or integrated-gradient (ig) estimate of the
        path_patch([s] -> [r]) effect, as a recovery fraction. Sender deltas are src - dst activations, receivers read
        the residual stream as in path_patch. ig interpolates a sender's delta into ALL listed receivers at once (one
        pass per sender and step), so with several receivers it attributes the sender's joint path and can differ from
        the single-edge patch where receivers interact (on SmolLM2-135M it was worse than grad, even flipping signs on k/v
        edges); with one receiver (receivers=[r]) it matches path_patch. For ranking many edges use grad."""
        from .engine import LabError

        self._eap_check_arch()
        cd, cs = self._get_ctx(dst), self._get_ctx(src)
        m = self._metric(cd, metric)
        m_dst, m_src = self._eval_metric(cd, m, [[]])[0], self._eval_metric(cs, m, [[]])[0]
        den = m_src - m_dst
        if abs(den) < 1e-6:
            raise LabError("src and dst have the same metric value: nothing to recover")
        S, R = self._eap_senders(senders, layers), self._eap_receivers(receivers, m)
        if any(r[0] == "logits" for r in R) and ("probe" in m or m.get("suffix")):
            raise LabError("receiver 'logits' needs a readout metric on a baked context (empty suffix), as in path_patch")
        if "probe" in m:
            pl = int(m["layer"])
            late = ([s for s in S if s[1] > pl] if senders is not None else []) + \
                   ([r for r in R if r[1] > pl] if receivers is not None else [])
            if late:
                raise LabError(f"probe reads layer {pl}: receivers/senders in later layers cannot affect it")
            S, R = [s for s in S if s[1] <= pl], [r for r in R if r[1] <= pl]
        valid = np.array([[self._eap_valid(s, r, self.L) for r in R] for s in S])
        if not S or not R or not valid.any():
            raise LabError("no valid (sender, receiver) pairs: senders must come before receivers")
        rpos = torch.tensor(self._pos(cd, receiver_pos))
        kvpos = torch.tensor(self._pos(cd, kv_pos))
        pos_of = [kvpos if r[0] in ("k", "v") else rpos for r in R]
        D, _ = self._eap_deltas(cs, cd, S, sender_pos)  # [S, T, d]
        # per receiver, the delta each sender puts on its read positions: [S, P_r, d]
        score = np.zeros((len(S), len(R)))
        order = list(range(len(S)))
        if method == "grad":
            pts = [self._eap_pt(r, p, torch.zeros(1, len(p), self.hf.config.hidden_size)) for r, p in zip(R, pos_of)]
            gs = self._eap_grads(cd, m, pts)
            for j, (g, p) in enumerate(zip(gs, pos_of)):
                score[:, j] = np.einsum("pd,spd->s", g[0].numpy(), D[:, p].numpy())
            n_runs = 1
        else:
            alphas = [(k + 0.5) / steps for k in range(steps)]
            copies = [(i, a) for i in order for a in alphas]
            vmask = torch.tensor(valid, dtype=torch.float32)
            for c0 in range(0, len(copies), IG_CHUNK):
                ch = copies[c0:c0 + IG_CHUNK]
                si = torch.tensor([i for i, _ in ch])
                al = torch.tensor([a for _, a in ch])[:, None, None]
                pts = []
                for j, (r, p) in enumerate(zip(R, pos_of)):
                    pts.append(self._eap_pt(r, p, al * D[si][:, p] * vmask[si, j][:, None, None]))
                gs = self._eap_grads(cd, m, pts)
                for j, (g, p) in enumerate(zip(gs, pos_of)):
                    dots = np.einsum("npd,npd->n", g.numpy(), D[si][:, p].numpy())
                    for k, i in enumerate(si.tolist()):
                        score[i, j] += dots[k] / steps
            n_runs = len(copies)
        score = score * valid
        rec = score / den
        # control: random sender deltas of the same norm per sender, first-order, same receivers
        gen = torch.Generator().manual_seed(0)
        Dr = torch.randn(D.shape, generator=gen)
        Dr = Dr * (D.abs().sum(-1, keepdim=True) > 0)  # same positions as the real delta
        Dr = Dr * (D.flatten(1).norm(dim=1) / Dr.flatten(1).norm(dim=1).clamp_min(1e-9))[:, None, None]
        gz = gs if method == "grad" else self._eap_grads(cd, m, [self._eap_pt(r, p, torch.zeros(1, len(p), self.hf.config.hidden_size)) for r, p in zip(R, pos_of)])
        ctrl = np.zeros((len(S), len(R)))
        for j, (g, p) in enumerate(zip(gz, pos_of)):
            ctrl[:, j] = np.einsum("pd,spd->s", g[0].numpy(), Dr[:, p].numpy())
        ctrl = np.abs(ctrl * valid / den)
        cand = np.flatnonzero(valid)
        flat = cand[np.argsort(-np.abs(rec.flat[cand]), kind="stable")][:top]
        gsz = self.H // self.hf.config.num_key_value_heads
        edges = []
        for f in flat:
            i, j = divmod(int(f), len(R))
            edges.append({"sender": self._eap_sname(S[i]), "receiver": self._eap_rname(R[j], gsz),
                          "score": round(float(rec[i, j]), 4)})
        cmax = float(ctrl.max())
        control = {"kind": "random sender delta, same norm and positions, first-order", "max_abs": round(cmax, 4),
                   "p99_abs": round(float(np.percentile(ctrl[valid], 99)), 4),
                   "top_above_control_max": int(sum(abs(e["score"]) > cmax for e in edges))}
        path = self._save(rec, f"eap_{method}_{src}_to_{dst}")
        return {"m_dst": m_dst, "m_src": m_src, "method": method, "site": "edge", "estimate": True, "verify": "path_sweep",
                "n_senders": len(S), "n_receivers": len(R), "n_edges": int(valid.sum()), "n_passes": n_runs,
                "sum_score": round(float(rec.sum()), 4), "edges": edges, "control": control, "array": path,
                "senders": [self._eap_sname(s) for s in S], "receivers": [self._eap_rname(r, gsz) for r in R],
                "note": ("score = estimated path_patch recovery of that one edge (sender -> receiver, others free). "
                         if method == "grad" or len(R) == 1 else
                         "ig with several receivers: score = the edge's share of the sender's JOINT path into all listed "
                         "receivers, not the single-edge patch; use method=grad to rank edges or receivers=[r] for ig. ") +
                        "Check top edges with path_sweep(receivers=[edge receiver], senders=[edge sender]); "
                        "'embed' senders have no exact check. Scores are not additive across edges."}

    def _eap_pt(self, r, p, val):
        return {"kind": "mlp_in" if r[0] == "mlp" else r[0], "l": self.L - 1 if r[0] == "logits" else r[1], "idx": r[2],
                "pos": p, "val": val}

    @staticmethod
    def _eap_sname(s):
        return ["embed"] if s[0] == "embed" else ([s[1], s[2]] if s[0] == "head" else ["mlp", s[1]])

    @staticmethod
    def _eap_rname(r, gsz):
        if r[0] == "logits":
            return "logits"
        if r[0] == "mlp":
            return ["mlp", r[1]]
        return [r[1], r[2] if r[0] == "q" else r[2] * gsz, r[0]]  # k/v: first head of the KV group (path_patch maps h -> h // gsz)

    def _eap_nodes(self, src, dst, site, metric, pos, top, steps):
        """Integrated-gradient node attribution (atp method=ig): for each unit, the mean over `steps` midpoints
        alpha of grad(metric at dst + alpha (src - dst) on that unit alone) . (src - dst), times 1: same output shape as
        the first-order atp. Cost: units x steps forward + backward passes (batched)."""

        cd, cs = self._get_ctx(dst), self._get_ctx(src)
        m = self._metric(cd, metric)
        m_dst, m_src = self._eval_metric(cd, m, [[]])[0], self._eval_metric(cs, m, [[]])[0]
        den = m_src - m_dst
        specs = pos if isinstance(pos, list) and site != "head" else [pos]
        pos_sets = [self._pos(cd, p) for p in specs]
        src_pos = [self._map_pos(cd, cs, ps, sp) for ps, sp in zip(pos_sets, specs)]
        pl = int(m["layer"]) if "probe" in m else self.L - 1
        units = [(l, h) for l in range(min(self.L, pl + 1)) for h in (range(self.H) if site == "head" else range(len(specs)))]
        delta = {}
        for l, h in units:
            j = 0 if site == "head" else h
            p, sp = pos_sets[j], src_pos[j]
            if site == "head":
                delta[(l, h)] = self._cached(src, "head", l)[sp][:, h] - self._cached(dst, "head", l)[p][:, h]
            else:
                delta[(l, h)] = self._cached(src, site, l)[sp] - self._cached(dst, site, l)[p]
        est = np.zeros((self.L, self.H if site == "head" else len(specs)))
        alphas = [(k + 0.5) / steps for k in range(steps)]
        copies = [(u, a) for u in units for a in alphas]
        for c0 in range(0, len(copies), IG_CHUNK):
            ch = copies[c0:c0 + IG_CHUNK]
            pts = []
            for (l, h) in sorted({u for u, _ in ch}):
                j = 0 if site == "head" else h
                dl = torch.stack([a * delta[(l, h)] if u == (l, h) else torch.zeros_like(delta[(l, h)]) for u, a in ch])
                pts.append({"kind": site, "l": l, "idx": h if site == "head" else 0,
                            "pos": torch.tensor(pos_sets[j]), "val": dl, "unit": (l, h)})
            # units of one site/layer share a hook only through separate points: each point is its own leaf
            gs = self._eap_grads(cd, m, pts)
            for pt, g in zip(pts, gs):
                l, h = pt["unit"]
                for k, (u, a) in enumerate(ch):
                    if u == (l, h):
                        est[l, h] += float((g[k] * delta[(l, h)]).sum()) / steps
        rec = est / den
        path = self._save(rec, f"atp_ig_{site}_{src}_to_{dst}")
        base = {"m_dst": m_dst, "m_src": m_src, "method": "ig", "ig_steps": steps, "estimate": True,
                "verify": "head_sweep" if site == "head" else "patch_sweep", "array": path}
        if site == "head":
            o = np.argsort(-np.abs(rec), axis=None)[:top]
            return {**base, "sum_est_recovery": round(float(rec.sum()), 3),
                    "top": [[int(i // self.H), int(i % self.H), round(float(rec.flat[i]), 3)] for i in o]}
        return {**base, "pos": specs, "recovery_est": rec.round(3).tolist()}
