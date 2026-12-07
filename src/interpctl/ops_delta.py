"""Edits as interventions: a weight edit applied as an activation intervention (the `delta` iv kind).

A `delta` iv adds a weight diff to a Linear as an activation intervention, `y[p, rows] += x[p, cols] @ Delta.T` on the Linear's
output at positions p, with Delta = B @ A kept in factored form (A [k, n_cols], B [n_rows, k]). An edit artifact (session / exported
directory) therefore runs on anything that can read and write activations, without weight access (the form a remote nnsight / NDIF
backend needs; `op_edit_ivs` makes the ivs). The kind is valid in the engine's ordinary ops (`run`, `patch_sweep`, `generate`, ...): the
iv resolver (`Engine._resolve_ivs`) calls `resolve_delta`, and the forward core (nnrun.plan) applies it inside the trace.

Resolved delta iv (dict): kind "delta", site "delta", layer, module, rows / cols (JSON selectors, None = all),
rows_ix / cols_ix (slice or index tensor), A / B (fp32 on the engine's device), pos_t (LongTensor of context positions, or None
for pos 'all': every position of whatever row the iv is applied to, so the metric suffix, teacher-forced candidate tokens and
decoded tokens all see the delta, like a weight edit; an explicit pos acts on those context positions of the prompt only).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import torch

from .ops_edit import _count as sel_count, _spec as norm_sel  # rows / cols selectors (the edit ops' own helpers)

DELTA_MODULE = re.compile(r"model\.layers\.(\d+)\.(self_attn|mlp)\.(\w+)$")


# ---------------------------------------------------------------------------------------------- delta ivs
def sel_ix(sp, device):
    """Selector -> slice (None, range) or LongTensor on `device`."""
    if sp is None:
        return slice(None)
    if isinstance(sp, dict):
        return slice(sp["start"], sp["end"])
    return torch.tensor(sp, dtype=torch.long, device=device)


def apply_delta(x: torch.Tensor, out: torch.Tensor, items: list) -> torch.Tensor:
    """In place on a Linear's output `out` [B, T, nr_total], given its input `x` [B, T, nc_total]: for every (row i, delta iv)
    in items, out[i, p, rows] += (x[i, p, cols] @ A.T) @ B.T at the iv's positions p (fp32, cast back to out.dtype); pos_t None
    = every position of the row (padding positions are after the real tokens, so causal attention never reads them)."""
    for i, iv in items:
        p = torch.arange(out.shape[1], device=out.device) if iv["pos_t"] is None else iv["pos_t"].to(out.device)
        if not len(p):
            continue
        xs = x[i, p][:, iv["cols_ix"]].float()  # [P, nc]
        upd = (xs @ iv["A"].T) @ iv["B"].T  # [P, nr]
        o, r = out[i], iv["rows_ix"]  # o is a view of out: assignments below write through
        if isinstance(r, slice):
            o[p, r] = (o[p, r].float() + upd).to(out.dtype)
        else:
            o[p[:, None], r[None, :]] = (o[p[:, None], r[None, :]].float() + upd).to(out.dtype)
    return out


def resolve_delta(eng, c: dict, iv: dict) -> dict:
    """JSON delta iv -> resolved dict on the engine's device. iv: {"kind": "delta", "ref": key | inline module / rows /
    cols / A / B, "pos": "all"}. Refs point into eng._delta_store (see edit_ivs). Errors name the module and shapes."""
    from .engine import LabError

    if iv.get("ref") is not None:
        st = eng._delta_store.get(iv["ref"])
        if st is None:
            raise LabError(f"unknown delta ref {iv['ref']!r}; have {sorted(eng._delta_store)[:10]} (create refs with edit_ivs)")
        module, rows, cols, A, B = st["module"], st["rows"], st["cols"], st["A"], st["B"]
    else:
        for k in ("module", "A", "B"):
            if k not in iv:
                raise LabError(f"inline delta iv needs 'ref' or module / A / B (missing {k!r})")
        module, rows, cols = iv["module"], iv.get("rows"), iv.get("cols")
        A, B = torch.tensor(iv["A"], dtype=torch.float32), torch.tensor(iv["B"], dtype=torch.float32)
    try:
        mod = eng.hf.get_submodule(module)
    except AttributeError:
        raise LabError(f"delta intervention: module {module!r} is not in the model") from None
    if not isinstance(mod, torch.nn.Linear):
        raise LabError(f"delta interventions cover Linear weights only; {module!r} is {type(mod).__name__}")
    m = DELTA_MODULE.match(module)
    if m is None:
        raise LabError(f"delta intervention: module {module!r} must be a decoder-layer Linear "
                       f"(model.layers.<l>.self_attn|mlp.<proj>)")
    nr, nc = mod.out_features, mod.in_features
    rows, cols = norm_sel(rows, nr, "rows"), norm_sel(cols, nc, "cols")
    nsr, nsc = sel_count(rows, nr), sel_count(cols, nc)
    if A.dim() != 2 or B.dim() != 2 or A.shape[1] != nsc or B.shape[0] != nsr or A.shape[0] != B.shape[1]:
        raise LabError(f"delta intervention on {module} (weight [{nr}, {nc}]): rows select {nsr}, cols select {nsc}, so A must be "
                       f"[k, {nsc}] and B [{nsr}, k]; got A {tuple(A.shape)}, B {tuple(B.shape)}")
    dev = eng.device
    spec = iv.get("pos", "all")
    pos_t = None if spec == "all" else torch.tensor(eng._pos(c, spec))  # 'all' = every position of every row, not just c's tokens
    return {"kind": "delta", "site": "delta", "layer": int(m.group(1)), "module": module, "rows": rows, "cols": cols,
            "rows_ix": sel_ix(rows, dev), "cols_ix": sel_ix(cols, dev), "A": A.float().to(dev), "B": B.float().to(dev),
            "pos_t": pos_t, "head": None, "allow_double": bool(iv.get("allow_double"))}


def factor_delta(delta: torch.Tensor):
    """Dense fp32 [nr, nc] -> (A [k, nc], B [nr, k], rel_err) by the thin SVD at full numerical rank (singular values
    > 1e-7 S_max): A = diag(sqrt S) V^T, B = U diag(sqrt S); B @ A reproduces delta to fp32."""
    delta = delta.detach().cpu().float()
    if not float(delta.abs().max()):
        return torch.zeros(1, delta.shape[1]), torch.zeros(delta.shape[0], 1), 0.0
    U, S, Vh = torch.linalg.svd(delta, full_matrices=False)
    k = max(1, int((S > 1e-7 * S.max()).sum()))
    r = S[:k].sqrt()
    A, B = r[:, None] * Vh[:k], U[:, :k] * r[None, :]
    return A.contiguous(), B.contiguous(), float((B @ A - delta).norm() / delta.norm())


def edits_to_ivs(src, store: dict, pos="all", prefix: str | None = None, model=None) -> list[dict]:
    """An edit session (the engine's `_edit` dict), or the path of an exported edit directory (manifest.json +
    diffs.safetensors), -> JSON delta ivs, one per edit, with refs "<prefix or session>:<edit id>" into `store` (the
    engine's _delta_store; tensors on cpu fp32). Rank-1 edits give A = v[None], B = alpha u[:, None]; dense edits are
    factored by `factor_delta`. With `model` (the HF model) edits on non-Linear parameters (embeddings, norms) are refused."""
    from .engine import LabError

    if isinstance(src, (str, Path)):
        from safetensors.torch import load_file

        d = Path(src)
        if not (d / "manifest.json").exists():
            raise LabError(f"no manifest.json in {d}")
        man = json.loads((d / "manifest.json").read_text())
        T = load_file(str(d / "diffs.safetensors"))
        name, edits = man.get("session", "edits"), []
        for ent in man["edits"]:
            e = {k: ent[k] for k in ("id", "kind", "param", "rows", "cols", "fro")}
            if ent["rep"] == "delta":
                e["delta"] = T[f"e{ent['id']}.delta"].float()
            else:
                e.update(alpha=float(ent["alpha"]), u=T[f"e{ent['id']}.u"].float(), v=T[f"e{ent['id']}.v"].float())
            edits.append(e)
    else:
        name, edits = src["name"], src["edits"]
    ivs = []
    for e in edits:
        param = e["param"]
        module = param[: -len(".weight")] if param.endswith(".weight") else None
        mod = None
        if module is not None and model is not None:
            try:
                mod = model.get_submodule(module)
            except AttributeError:
                mod = None
        if module is None or (model is not None and not isinstance(mod, torch.nn.Linear)) or not DELTA_MODULE.match(module):
            raise LabError(f"edit {e['id']} is on {param!r}: delta interventions cover Linear weights only "
                           f"(decoder-layer self_attn / mlp projections), not embeddings, norms or lm_head")
        if "delta" in e:
            A, B, rel = factor_delta(e["delta"])
            rep = "dense"
        else:
            A, B, rel, rep = e["v"].detach().cpu().float()[None], (e["alpha"] * e["u"].detach().cpu().float())[:, None], 0.0, "rank1"
        key = f"{prefix or name}:{e['id']}"
        fro = float(e["fro"]) if e.get("fro") is not None else float((B @ A).norm())
        store[key] = {"module": module, "rows": e["rows"], "cols": e["cols"], "A": A, "B": B, "fro": fro, "rep": rep,
                      "edit": e["id"], "k": int(A.shape[0]), "rel_err": rel}
        ivs.append({"kind": "delta", "ref": key, "module": module, "rows": e["rows"], "cols": e["cols"], "rep": rep,
                    "k": int(A.shape[0]), "fro": fro, "rel_err": rel, "pos": pos})
    return ivs


class DeltaOps:
    """Mixin for Engine (see engine.py for helpers: _pos, _resolve_ivs, _edit, _edit_dir, ...)."""

    @property
    def _delta_store(self) -> dict:
        """ref -> {"module", "rows", "cols", "A", "B", "fro", "rep", "edit", "k", "rel_err"} (cpu fp32 factors), see edit_ivs."""
        return self.__dict__.setdefault("_delta_store_d", {})

    def _delta_guard(self, riv: list[dict]):
        """Refuse delta ivs on a parameter an active edit session (or legacy weights_edit) has already changed: the edit would be
        applied twice (the intervention runs on the engine's own weights). An iv with "allow_double": true is exempt."""
        from .engine import LabError

        riv = [iv for iv in riv if not iv.get("allow_double")]
        s = self._edit
        touched = (set(s["base"]) if s else set()) | set(self.orig_weights)
        hit = sorted({iv["module"] + ".weight" for iv in riv if iv["kind"] == "delta"} & touched)
        if hit:
            who = f"session {s['name']!r}" if s else "weights_edit"
            raise LabError(f"{who} is still applied on {hit}; running its delta ivs on top would apply the edit twice. "
                           f"edit_rollback first (edit_export keeps the diffs), or give the delta iv allow_double=true")

    # ================================================================== OPS
    def op_edit_ivs(self, name: str | None = None, src: str | None = None, pos="all", prefix: str | None = None):
        """Turn the active edit session's edits (or an exported edit directory `src`) into `delta` interventions: one per edit,
        stored under refs '<prefix or session>:<edit id>' (cpu fp32 factors). A delta iv makes the Linear behave as if its weight
        region had Delta added: for every position in `pos` (default 'all' = every token of every row the backend runs: context,
        metric suffix, teacher-forced candidates and decoded tokens, like a weight edit; 'decision' = only the last context token,
        which tells which positions an edit acts through), y[p, rows] += x[p, cols] @ Delta.T on the module's output. Rank-1 edits give A = v[None],
        B = alpha u[:, None]; dense diffs are factored by a thin SVD at full numerical rank (singular values > 1e-7 S_max), so the
        hook costs O(P (n_cols + n_rows) k). Returns {"ivs": [{"kind": "delta", "ref", "module", "rows", "cols", "rep": "rank1" |
        "dense", "k", "fro", "rel_err", "pos"}], "n", "params", "warning"?}. Pass the ivs to the engine's ordinary ops (run, generate,
        patch_sweep, head_sweep, ...). They run on the engine's own weights: if the session is still applied, running its delta ivs applies
        the edit twice (a warning here; the ops refuse unless the iv has allow_double=true), so export, edit_rollback, then run the ivs (a run with
        the clean weights + ivs reproduces the weight-edited model: ~1e-4 in fp32; in bf16 only to
        ~0.4 max |d logp| over the vocabulary, Qwen3-1.7B bench W4). Refuses edits on
        non-Linear parameters (embeddings, norms, lm_head): 'delta interventions cover Linear weights only'. Cost: SVDs of the
        edits' regions, no forward."""
        self._need("backend", "edit_ivs")  # HF softmax decoder layers: the delta modules are model.layers.<l>.self_attn|mlp.<proj>
        from .engine import LabError

        if src is not None:
            sd = self._edit_dir(src)  # a relative name is under <workdir>/edits/ (see edit_export)
            if not sd.is_dir():
                raise LabError(f"src {src!r} ({sd} on the server) is not an exported edit directory (edit_export writes manifest.json + diffs.safetensors)")
            ivs = edits_to_ivs(str(sd), self._delta_store, pos, prefix, self.hf)
        else:
            s = self._edit_sess(name) if name else self._edit
            if s is None:
                raise LabError("no active edit session; start one with edit_begin or pass src=<exported edit directory>")
            ivs = edits_to_ivs(s, self._delta_store, pos, prefix, self.hf)
        params = sorted({iv["module"] + ".weight" for iv in ivs})
        res = {"ivs": ivs, "n": len(ivs), "params": params}
        s = self._edit
        if s is not None and (src is None or set(params) & set(s["base"])):
            res["warning"] = f"session {s['name']} is still applied; edit_rollback before running its delta ivs"
        return res
