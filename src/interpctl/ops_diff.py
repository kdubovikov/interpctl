"""Model diffing: load what a fine-tune changed as an edit session (edit_from_model), then compare base and fine-tuned
activations on the same contexts (diff_run).

edit_from_model turns W_ft - W_base into ordinary edit-session diffs (one dense edit of kind 'from_model' per changed
parameter), so every session op works on a fine-tune: edit_rollback restores the base bit-exactly, edit_eval scores
base vs fine-tuned per item, edit_export / edit_ivs move the diff, and params= / scale= apply part of it (which modules, how
much) to localize a behaviour change. diff_run runs each context once at base and once at the session's weights."""

from __future__ import annotations

import fnmatch
import json
import re
from pathlib import Path

import torch

from .ops_edit import _apply_diff
from .ops_lora import lora_merge

LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def _module(p: str) -> str:
    """Short module type of a parameter name: q_proj, down_proj, input_layernorm, embed_tokens, lm_head, norm, ..."""
    parts = p.split(".")
    return parts[-2] if parts[-1] in ("weight", "bias") and len(parts) > 1 else parts[-1]


def _ckpt_dir(src: str) -> Path:
    """Local directory of a checkpoint or adapter: `src` itself, or a Hub snapshot (safetensors + json files only)."""
    d = Path(src).expanduser()
    if d.is_dir():
        return d
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(src, allow_patterns=["*.safetensors", "*.json"]))


def _target_err(Wn: torch.Tensor, B: torch.Tensor, T: torch.Tensor, scale: float, block: int = 4096):
    """(max |Wn - (B + scale (T - B))|, number of entries where it is nonzero), in float64, in row blocks (embeddings)."""
    m, n = 0.0, 0
    for i in range(0, B.shape[0], block):
        b = B[i:i + block].double()
        e = (Wn[i:i + block].double() - (b + scale * (T[i:i + block].double() - b))).abs()
        m, n = max(m, float(e.max())), n + int((e != 0).sum())
    return m, n


class _CpuParams(dict):
    """Parameter dict whose values are read as CPU fp32 copies (lora_merge adds CPU factors to them)."""

    def __getitem__(self, k):
        return super().__getitem__(k).detach().float().cpu()


class DiffOps:
    """Mixin for Engine (edit sessions: ops_edit.py; forward and positions: engine.py)."""

    def op_edit_from_model(self, src: str, name: str | None = None, params: list | None = None, exclude: list | None = None,
                           scale: float = 1.0, strict: bool = True, note: str = ""):
        """Open an edit session whose edits are what a fine-tune changed: for every selected parameter,
        W <- W_base + scale * (W_ft - W_base), stored as an exact dense diff (kind 'from_model'; edit_status lists them).
        src: a fine-tuned checkpoint (local directory or Hub id; *.safetensors, same architecture and parameter names as the
        loaded base) or a PEFT LoRA adapter directory (adapter_config.json; plain LoRA, merged as peft's merge_and_unload does).
        params / exclude: fnmatch patterns on parameter names (e.g. ["model.layers.1[0-5].*"], ["*mlp*"]); only matching
        parameters are applied, so a behaviour change can be localized by applying part of the diff. scale: dose (0.5 = half
        the change; 0 = a no-op session, a control). strict: refuse checkpoint tensors the base has no parameter for (other
        than buffers and a tied lm_head equal to the embedding); strict=false skips them with a warning.
        Returns: changed / unchanged counts, the overall relative change ||dW||/||W||, per-layer and per-module-type relative
        change, the 15 largest per-parameter changes, `max_abs_err` = max |W - (W_base + scale (W_ft - W_base))| over the
        changed parameters, computed in float64 against the exact target (at scale 1: |W - W_ft|), and `n_inexact`, the number of
        entries where it is nonzero. Even in fp32 with fp32-representable W_ft it can be a few ulps of W_base: the stored diff
        is fl(W_ft - W_base), and W_base + fl(W_ft - W_base) misses W_ft where an entry of order 1 becomes tiny (Qwen3-1.7B-Base
        -> Qwen3-1.7B, fp32: 9.3e-10 = 2^-30 on embed_tokens). `table` is a JSON with every parameter. Memory: the session keeps a
        CPU fp32 copy of every changed parameter's base and its diff (a full fine-tune of a 1.7B model: ~14 GB of host RAM;
        use params= to limit). Then diff_run, edit_eval, or any op with and without the session (edit_rollback ends it)."""
        from .engine import LabError

        if self._edit is not None:
            raise LabError(f"edit session {self._edit['name']!r} is active; edit_rollback it first")
        self._edit_guard()
        d = _ckpt_dir(src)
        P, warn = self._params(), []

        def keep(p):
            return (not params or any(fnmatch.fnmatch(p, g) for g in params)) and not any(fnmatch.fnmatch(p, g) for g in exclude or [])

        if (d / "adapter_config.json").exists():
            kind = "lora"
            try:
                ft = lora_merge(str(d), _CpuParams(P))
            except (ValueError, KeyError) as e:
                raise LabError(f"cannot merge adapter {d}: {e}") from None
            ft = {p: t for p, t in ft.items() if keep(p)}
        else:
            kind = "checkpoint"
            files = sorted(d.glob("*.safetensors"))
            if not files:
                raise LabError(f"no *.safetensors or adapter_config.json in {d} (.bin checkpoints: convert to safetensors first)")
            from safetensors import safe_open

            buffers = {n for n, _ in self.hf.named_buffers()}
            tied = bool(getattr(self.hf.config, "tie_word_embeddings", False))
            ft, unknown = {}, []
            for f in files:
                with safe_open(str(f), framework="pt") as fh:
                    for k in fh.keys():
                        if k in P:
                            if keep(k):
                                ft[k] = fh.get_tensor(k)
                        elif k == "lm_head.weight" and tied:
                            warn.append("checkpoint has lm_head.weight but the base ties it to embed_tokens; ignored (check that the fine-tune kept them tied)")
                        elif k not in buffers:
                            unknown.append(k)
            if unknown:
                msg = f"{len(unknown)} checkpoint tensors have no parameter in the base (e.g. {unknown[:5]}): another architecture?"
                if strict:
                    raise LabError(msg + " strict=false skips them")
                warn.append(msg + " skipped")
            missing = [p for p in P if keep(p) and p not in ft]
            if missing:
                warn.append(f"{len(missing)} selected base parameters are absent from the checkpoint and stay at base (e.g. {missing[:5]})")
        bad = [p for p, t in ft.items() if tuple(t.shape) != tuple(P[p].shape)]
        if bad:
            raise LabError(f"shape mismatch on {len(bad)} parameters (e.g. {bad[0]}: {tuple(ft[bad[0]].shape)} vs base "
                           f"{tuple(P[bad[0]].shape)}); resized vocabularies and other architectures are not supported")
        if not ft:
            raise LabError("no parameter selected (check params= / exclude=)")

        name = name or f"diff:{Path(src).name}"
        self.op_edit_begin(name, note=note or f"edit_from_model {src} (scale {scale})")
        s = self._edit
        rows, unchanged, max_err, n_inexact = [], 0, 0.0, 0
        with torch.no_grad():
            for p in sorted(ft):
                W = P[p]
                B = W.detach().float().cpu().clone()
                target = ft[p].float().cpu()
                dl = float(scale) * (target - B)
                if not bool((dl != 0).any()):
                    unchanged += 1
                    continue
                self._touch(s, p)
                _apply_diff(W, {"rows": None, "cols": None, "delta": dl})
                Wn = W.detach().float().cpu()
                e_max, e_n = _target_err(Wn, B, target, float(scale))
                max_err, n_inexact = max(max_err, e_max), n_inexact + e_n
                real = Wn - B  # the realised change (after the cast to the server dtype)
                fro = float(real.norm())
                e = {"id": len(s["edits"]), "kind": "from_model", "param": p, "shape": list(W.shape), "rows": None, "cols": None,
                     "fro": fro, "rel": fro / max(float(B.norm()), 1e-30), "n_changed": int((real != 0).sum()),
                     "args": {"src": str(src), "source": kind, "scale": float(scale)}, "note": "", "delta": real,
                     "base_norm": float(B.norm())}
                s["edits"].append(e)
                rows.append(e)
        self.cache.clear()

        def agg(key):
            g = {}
            for e in rows:
                k = key(e["param"])
                a = g.setdefault(k, [0.0, 0.0])
                a[0] += e["fro"] ** 2
                a[1] += e["base_norm"] ** 2
            return {k: (v[0] / max(v[1], 1e-30)) ** 0.5 for k, v in g.items()}

        def layer(p):
            m = LAYER_RE.search(p)
            return int(m.group(1)) if m else "other"

        per_layer, per_module = agg(layer), agg(_module)
        tot_d, tot_b = sum(e["fro"] ** 2 for e in rows), sum(e["base_norm"] ** 2 for e in rows)
        table = self.workdir / "diffs" / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', name)}.json"
        table.parent.mkdir(parents=True, exist_ok=True)
        table.write_text(json.dumps([{k: e[k] for k in ("param", "shape", "fro", "rel", "n_changed", "base_norm")} for e in rows], indent=0))
        for e in rows:
            del e["base_norm"]
        res = {"session": name, "source": kind, "src": str(d), "scale": float(scale), "n_changed_params": len(rows),
               "n_unchanged_params": unchanged, "rel_total": (tot_d / max(tot_b, 1e-30)) ** 0.5,
               "per_layer": [[k, per_layer[k]] for k in sorted(k for k in per_layer if k != "other")]
               + ([["other", per_layer["other"]]] if "other" in per_layer else []),
               "per_module": dict(sorted(per_module.items(), key=lambda kv: -kv[1])),
               "top_params": [[e["param"], e["rel"], e["fro"]] for e in sorted(rows, key=lambda e: -e["rel"])[:15]],
               "max_abs_err": max_err, "n_inexact": n_inexact, "table": str(table.resolve())}
        if warn:
            res["warnings"] = warn
        return res

    def op_diff_run(self, ctxs, name: str | None = None, pos="all", layers="all", metric=None, top: int = 15,
                    save_dirs: str | None = None):
        """Run each context once with the base weights and once with the active edit session's weights (e.g. a fine-tune loaded
        by edit_from_model) and report how they differ. ctxs: a context name or a list. pos: positions compared (any position
        spec; default all tokens). Returns:
          per_layer   for each layer's residual output: mean over contexts x positions of ||h_ft - h_base|| / ||h_base|| (rel)
                      and of cos(h_ft, h_base) (cos)
          kl          mean and max over positions of KL(p_ft || p_base) of the next-token distribution, and the `top` positions
                      with the largest KL (context, position, the token there, the token that follows)
          tokens      mean change in next-token probability over all compared positions: the `top` tokens the session
                      promotes and suppresses (probabilities, so tail tokens with large log-prob swings do not dominate)
          per_ctx     per context: mean KL, the metric at base and edited (if the context has one or metric= is given), and
                      the top-5 next tokens at the last position under each
        save_dirs=prefix registers the mean residual difference at each layer as direction '<prefix>:L<l>' (site resid,
        usable by dir_vocab, dir_project, steering ops), and returns the vocabulary readout of the 3 layers with the largest
        rel. Cost: two forwards per context (log-probs at every compared position: positions x vocab floats each)."""
        from .engine import LabError

        s = self._edit_sess(name) if name else self._edit
        if s is None:
            raise LabError("no active edit session: load a fine-tune with edit_from_model (or edit_begin / edit_import) first")
        names = [ctxs] if isinstance(ctxs, str) else list(ctxs)
        Ls = list(range(self.L)) if layers == "all" else [int(l) for l in layers]
        cs = [self._get_ctx(n) for n in names]
        ps = [self._pos(c, pos) for c in cs]

        def runs():
            out = []
            for c, p in zip(cs, ps):
                last = len(c["ids"]) - 1
                lp, got = self._forward([c["ids"]], [[]], capture={"resid": Ls}, lp_pos=[p + ([] if last in p else [last])])
                hs = {l: got["resid"][l][0, p] for l in Ls}
                mv = None
                try:
                    mv = self._eval_metric(c, self._metric(c, metric), [[]])[0]
                except LabError:
                    pass
                out.append((lp[0][: len(p)], hs, mv, lp[0][p.index(last) if last in p else len(p)]))
            return out

        with self._at_base(s):
            base = runs()
        ed = runs()

        rel = {l: [] for l in Ls}
        cos = {l: [] for l in Ls}
        dsum = {l: torch.zeros(self.d) for l in Ls}
        kls, dp, n_pos, per_ctx = [], None, 0, []
        for n, c, p, (lb, hb, mb, lastb), (le, he, me, laste) in zip(names, cs, ps, base, ed):
            for l in Ls:
                a, b = hb[l], he[l]
                rel[l].append((b - a).norm(dim=-1) / a.norm(dim=-1).clamp_min(1e-30))
                cos[l].append(torch.nn.functional.cosine_similarity(a, b, dim=-1))
                dsum[l] += (b - a).sum(0)
            kl = (le.exp() * (le - lb)).sum(-1)
            d = (le.exp() - lb.exp()).sum(0)
            dp = d if dp is None else dp + d
            n_pos += len(p)
            ids = c["ids"]
            for i, q in enumerate(p):
                kls.append((float(kl[i]), n, q, self.tok.decode([ids[q]]), self.tok.decode([ids[q + 1]]) if q + 1 < len(ids) else None))
            row = {"ctx": n, "kl_mean": float(kl.mean()), "top_next_base": self._topk(lastb, 5), "top_next_edited": self._topk(laste, 5)}
            if mb is not None:
                row.update(metric_base=mb, metric_edited=me)
            per_ctx.append(row)
        per_layer = [[l, float(torch.cat(rel[l]).mean()), float(torch.cat(cos[l]).mean())] for l in Ls]
        dp = dp / max(n_pos, 1)
        up, dn = dp.topk(top), (-dp).topk(top)
        kls.sort(key=lambda x: -x[0])
        res = {"session": s["name"], "n_ctx": len(names), "n_positions": n_pos, "per_layer": per_layer,
               "per_layer_cols": ["layer", "rel", "cos"],
               "kl": {"mean": sum(k[0] for k in kls) / max(len(kls), 1), "max": kls[0][0] if kls else 0.0,
                      "top": [list(k) for k in kls[:top]], "top_cols": ["kl", "ctx", "pos", "token", "next_token"]},
               "tokens": {"promoted": [[self.tok.decode([int(i)]), float(v)] for v, i in zip(up.values, up.indices)],
                          "suppressed": [[self.tok.decode([int(i)]), -float(v)] for v, i in zip(dn.values, dn.indices)]},
               "per_ctx": per_ctx}
        if save_dirs:
            saved = {}
            for l in Ls:
                vec = dsum[l] / max(n_pos, 1)
                self.dirs[f"{save_dirs}:L{l}"] = {"vec": vec, "layer": l, "site": "resid", "norm": float(vec.norm()), "how": "diff_run",
                                                   "session": s["name"], "ctxs": names, "pos": pos}
                saved[l] = float(vec.norm())
            best = [r for r in sorted(per_layer, key=lambda r: -r[1])[:3] if r[1] > 0]
            res["dirs"] = {"names": [f"{save_dirs}:L{l}" for l in Ls], "norms": [[l, saved[l]] for l in Ls],
                           "vocab": {f"{save_dirs}:L{r[0]}": self._vocab(self.dirs[f"{save_dirs}:L{r[0]}"]["vec"]) for r in best}}
        return res

    def _topk(self, lp: torch.Tensor, k: int):
        t = lp.topk(k)
        return [[self.tok.decode([int(i)]), float(v)] for v, i in zip(t.values, t.indices)]
