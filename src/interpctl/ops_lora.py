"""Export an edit session's diffs as a PEFT LoRA adapter (adapter_config.json + adapter_model.safetensors) that vLLM's runtime
LoRA endpoint, peft.PeftModel.from_pretrained and nnsight's peft= argument load. Rank-1 diffs convert exactly, dense diffs by
a truncated SVD whose error is reported and bounded (that conversion is ours). The adapter's config is written by `peft.LoraConfig`
and the verify round trip loads and merges the written file with peft itself (`PeftModel.from_pretrained` + `merge_and_unload` on a
skeleton of the touched Linears), so the file is checked by the library that defines the format. The weights file is written with
safetensors in PEFT's key layout (`base_model.model.<module>.lora_{A,B}.weight`), which is what `PeftModel.save_pretrained` writes; a
PeftModel with every targeted Linear instantiated would be needed to let peft write it. peft is the optional extra `interpctl[lora]`;
the pure factor functions work without it. vLLM-specific knowledge (accepted ranks) lives here; nothing imports vllm."""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

import torch

from .ops_edit import FORMATS_READ as EDIT_FORMATS
from .ops_edit import _ix, _sha

FORMAT = "interpctl-lora/1"
PARAM_RE = re.compile(r"model\.layers\.(\d+)\.(self_attn|mlp)\.([a-z0-9_]+_proj)\.weight")
KEY_RE = re.compile(r"base_model\.model\.(.+)\.lora_([AB])(?:\.default)?\.weight")  # PEFT's saved keys carry no .default
DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
EPS = {"float32": 1.2e-7, "bfloat16": 7.8e-3, "float16": 9.8e-4}
# --max-lora-rank values vLLM accepts (verified in vllm 0.30.0, vllm/config/lora.py: MaxLoRARanks)
VLLM_RANKS = (1, 8, 16, 32, 64, 128, 256, 320, 512)


# ---------------------------------------------------------------------------------------------- pure functions
def _sel(sp, n: int):
    """Row/col selector (None | {"start","end"} | index list) as something indexable (slice or LongTensor)."""
    if sp is None:
        return slice(None)
    if isinstance(sp, dict):
        return slice(sp["start"], sp["end"])
    return torch.tensor(sp, dtype=torch.long)


def _delta(e: dict) -> torch.Tensor:
    return e["delta"] if "delta" in e else e["alpha"] * (e["u"][:, None] * e["v"][None, :])


def lora_factors(e: dict, rank: int, tol: float):
    """Factor pair of one stored diff on its own region: (A [k, nc], B [nr, k], rel_err, k_tol) with B @ A ~ the region's delta.
    Rank-1 diffs (alpha, u, v): A = v, B = alpha * u, exact (rel_err 0, k_tol 1). Dense diffs (delta): thin SVD in fp32,
    A = diag(sqrt(S_k)) V_k^T, B = U_k diag(sqrt(S_k)), k = min(rank, #singular values > 1e-7 * S_max) (at least 1);
    rel_err = ||delta - B A||_F / ||delta||_F from the dropped singular values (0 when nothing above 1e-7 * S_max is dropped);
    k_tol = the smallest k whose rel_err <= tol."""
    if "delta" not in e:
        u, v, a = e["u"].float(), e["v"].float(), float(e["alpha"])
        return v[None, :].clone(), (a * u)[:, None].clone(), 0.0, 1
    D = e["delta"].float()
    nr, nc = D.shape
    U, S, Vh = torch.linalg.svd(D, full_matrices=False)
    if S.numel() == 0 or float(S[0]) == 0.0:  # an all-zero diff: one zero pair keeps the shapes uniform
        return torch.zeros(1, nc), torch.zeros(nr, 1), 0.0, 1
    n_sig = int((S > 1e-7 * S[0]).sum())
    k = max(1, min(int(rank), n_sig))
    tail2 = torch.flip(torch.cumsum(torch.flip(S.double() ** 2, [0]), 0), [0])  # tail2[i] = sum_{j>=i} S_j^2
    tot = float(tail2[0])

    def err(kk):
        return 0.0 if kk >= n_sig else (float(tail2[kk]) / tot) ** 0.5
    k_tol = next((kk for kk in range(1, n_sig + 1) if err(kk) <= tol), n_sig)
    sq = S[:k].sqrt()
    return (sq[:, None] * Vh[:k]).contiguous(), (U[:, :k] * sq[None, :]).contiguous(), err(k), k_tol


def lora_embed(A, B, rows, cols, out: int, inp: int):
    """Region factors -> full-shape factors: A_full [k, inp] with A in the selected columns, B_full [out, k] with B in the selected
    rows, zeros elsewhere, so B_full @ A_full is the delta embedded in an [out, inp] zero matrix."""
    k = A.shape[0]
    Af, Bf = torch.zeros(k, inp, dtype=A.dtype), torch.zeros(out, k, dtype=B.dtype)
    Af[:, _sel(cols, inp)] = A
    Bf[_sel(rows, out), :] = B
    return Af, Bf


def lora_pad(A, B, r: int):
    """Zero-pad rank k to r: extra rows of A and extra columns of B are zero (B @ A unchanged)."""
    k = A.shape[0]
    if k > r:
        raise ValueError(f"cannot pad rank {k} down to {r}")
    return (torch.cat([A, A.new_zeros(r - k, A.shape[1])], 0).contiguous(),
            torch.cat([B, B.new_zeros(B.shape[0], r - k)], 1).contiguous())


def _mod(param: str) -> str:
    return "base_model.model." + param[:-len(".weight")]


def lora_state_dict(per_param: dict, r: int, untouched: list, shapes: dict) -> dict:
    """PEFT state dict: base_model.model.<module path>.lora_A.weight [r, in] / lora_B.weight [out, r] for every touched parameter
    (factors padded to r) plus all-zero pairs for the `untouched` parameter names (shapes[param] = [out, in])."""
    sd = {}
    for p, (A, B) in per_param.items():
        A, B = lora_pad(A, B, r)
        sd[f"{_mod(p)}.lora_A.weight"], sd[f"{_mod(p)}.lora_B.weight"] = A, B
    for p in untouched:
        out, inp = shapes[p]
        sd[f"{_mod(p)}.lora_A.weight"], sd[f"{_mod(p)}.lora_B.weight"] = torch.zeros(r, inp), torch.zeros(out, r)
    return sd


def _peft():
    try:
        import peft
    except ImportError:
        from .engine import LabError

        raise LabError("edit_export_lora writes and checks its adapter with peft, which is not installed; pip install 'interpctl[lora]'") from None
    return peft


def peft_lora_config(model: str, r: int, target_modules: list):
    """The adapter's `peft.LoraConfig` (lora_alpha = r, so PEFT's scale is 1 and dW = B @ A; plain LoRA, no dropout / rslora / dora). Written
    to adapter_config.json by `config.save_pretrained`: the fields are PEFT's own, which is what vLLM's PEFTHelper reads."""
    return _peft().LoraConfig(r=int(r), lora_alpha=int(r), lora_dropout=0.0, bias="none", task_type="CAUSAL_LM", target_modules=list(target_modules),
                              base_model_name_or_path=model, inference_mode=True)


def lora_config(model: str, r: int, target_modules: list) -> dict:
    """adapter_config.json as a dict: peft's own LoraConfig fields (target_modules sorted)."""
    d = peft_lora_config(model, r, target_modules).to_dict()
    return {**d, "target_modules": sorted(d["target_modules"])}


def _skeleton(weights: dict):
    """An nn.Module tree holding only the given Linears under their paths in the model ('model.layers.0.self_attn.o_proj.weight' -> Linear
    at model.layers.0.self_attn.o_proj, weight = a copy, float32): what peft needs to load an adapter and merge it for those modules."""
    class _Root(torch.nn.Module):
        def prepare_inputs_for_generation(self, *a, **k):  # PeftModelForCausalLM (task_type CAUSAL_LM) looks for it on its base
            return {}
    root = _Root()
    for p, w in weights.items():
        *path, leaf = p[:-len(".weight")].split(".")
        node = root
        for part in path:
            if not hasattr(node, part):
                node.add_module(part, torch.nn.Module())
            node = getattr(node, part)
        lin = torch.nn.Linear(w.shape[1], w.shape[0], bias=False)
        lin.weight = torch.nn.Parameter(w.detach().float().clone(), requires_grad=False)
        node.add_module(leaf, lin)
    return root


def lora_merge(adapter_dir: str, base: dict) -> dict:
    """What peft's merge_and_unload computes, by peft: the adapter in `adapter_dir` is loaded with `PeftModel.from_pretrained` onto a skeleton of
    the Linears named in `base` ({param name: tensor}) and merged (W = base + (lora_alpha / r) B A in fp32). Returns {param name: merged fp32}
    for the parameters the adapter touches. Adapter keys for parameters missing from `base` are skipped if their factors are all zero
    (padding) and are an error otherwise."""
    import warnings

    peft = _peft()
    from peft.utils import load_peft_weights

    d = Path(adapter_dir)
    cfg = json.loads((d / "adapter_config.json").read_text())
    if cfg.get("use_rslora") or cfg.get("use_dora") or cfg.get("rank_pattern") or cfg.get("alpha_pattern"):
        raise ValueError("lora_merge supports plain LoRA only (no rslora / dora / rank_pattern / alpha_pattern)")
    sd = load_peft_weights(str(d), device="cpu")
    touched = {}
    for k, A in sd.items():
        m = KEY_RE.fullmatch(k)
        if not m or m.group(2) != "A":
            continue
        B = sd[k.replace(".lora_A.", ".lora_B.")]
        p = m.group(1) + ".weight"
        if p not in base:
            if float(A.abs().max()) > 0 and float(B.abs().max()) > 0:
                raise ValueError(f"adapter changes {p}, which is not in `base`")
            continue
        touched[p] = base[p]
    if not touched:
        return {}
    skel = _skeleton(touched)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*adapter keys.*")  # zero pairs of modules outside the skeleton (pad_untouched)
        pm = peft.PeftModel.from_pretrained(skel, str(d))
    merged = pm.merge_and_unload()
    return {p: merged.get_parameter(p).detach().float().clone() for p in touched}


def _sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _short(x):
    return x if not isinstance(x, list) or len(x) <= 16 else {"n_indices": len(x)}


def _rank_pow2(r: int):
    """Smallest --max-lora-rank value vLLM accepts that is >= r (None if r exceeds the largest)."""
    return next((v for v in VLLM_RANKS if v >= r), None)


class LoraOps:
    """Mixin for Engine (see engine.py for helpers: _params, _edit; ops_edit.py for the diff format)."""

    def _lora_edits_from_dir(self, d: Path):
        """(manifest, edits with tensors, base_sha) of an edit_export directory; the diff tensors are checked against their sha256."""
        from safetensors.torch import load_file

        from .engine import LabError

        if not (d / "manifest.json").exists():
            raise LabError(f"no manifest.json in {d}")
        man = json.loads((d / "manifest.json").read_text())
        if man.get("format") not in EDIT_FORMATS:
            raise LabError(f"unknown format {man.get('format')!r}")
        T = load_file(str(d / "diffs.safetensors"))
        edits = []
        for ent in man["edits"]:
            e = {k: ent[k] for k in ("id", "kind", "param", "shape", "rows", "cols", "fro", "rel", "n_changed", "args", "note") if k in ent}
            for k, h in ent["tensor_sha256"].items():
                if _sha(T[f"e{ent['id']}.{k}"]) != h:
                    raise LabError(f"diff tensor e{ent['id']}.{k} is corrupt (sha256 mismatch)")
            if ent["rep"] == "delta":
                e["delta"] = T[f"e{ent['id']}.delta"].float()
            else:
                e.update(alpha=ent["alpha"], u=T[f"e{ent['id']}.u"].float(), v=T[f"e{ent['id']}.v"].float())
            edits.append(e)
        return man, edits, {p: i["base_sha256"] for p, i in man["params"].items()}

    def op_edit_export_lora(self, path: str, name: str | None = None, src: str | None = None, rank: int = 16, tol: float = 1e-3,
                            pad_untouched: bool = False, dtype: str = "float32", overwrite: bool = False, verify: bool = True):
        """Convert the active edit session `name` (default: the active one), or an exported edit directory `src` (the output of
        edit_export; no session needed, the engine only supplies parameter shapes), into a PEFT LoRA adapter directory `path`
        that vLLM (--enable-lora), peft.PeftModel.from_pretrained and nnsight (peft=) load. Does not change the weights or the session.
        Conversion per touched parameter model.layers.<l>.<self_attn|mlp>.<proj>.weight: a rank-1 diff (alpha, u, v) becomes
        one factor pair exactly (A = v, B = alpha u; a project_out edit is rank 1); a dense diff (scale, set_from) becomes
        k <= rank pairs by a truncated SVD (A = sqrt(S) V^T, B = U sqrt(S)) with rel_err = ||delta - BA||_F / ||delta||_F (0
        when its true rank is <= rank, e.g. scale of a few rows or of a head's o_proj columns, rank <= head_dim). If rel_err > tol
        the op raises, naming the rank that would meet tol (retry with rank=that). Edits on the same parameter concatenate
        (diffs are additive); the adapter rank is r = max over parameters of the summed k, shorter ones are zero-padded, and
        lora_alpha = r so PEFT's scale is 1 and dW = B @ A. Only per-layer projection matrices can be exported (q/k/v/o,
        gate/up/down): embeddings, lm_head and norms are refused (use edit_export). Untouched modules: by default they are omitted (a
        PEFT-trained adapter would carry zero pairs for them); vLLM 0.30.0 loads such adapters (identical outputs to the padded one) and
        PEFT 0.18.1 loads them too, with a "missing adapter keys" warning and the right logits (lora_B initialises to zero).
        pad_untouched=True writes all-zero pairs for every (layer, module) whose module name is in target_modules (about
        n_layers x n_modules x r x (in + out) x 4 bytes: 59 MB vs 2 MB for one o_proj head edit at r=129 on Qwen3-1.7B).
        Files: adapter_config.json (PEFT LoraConfig fields), adapter_model.safetensors (keys
        base_model.model.<module path>.lora_A.weight [r, in] / lora_B.weight [out, r], tensors in `dtype` = float32 | bfloat16 |
        float16), lab_lora_manifest.json (source edits with k and rel_err, per-module rank / n_rank1 / n_dense / rel_err, sha256
        of the files and of the base weights). Refuses if adapter_config.json exists unless overwrite=true.
        verify=True reloads the written file, merges W = base + (lora_alpha / r) B A in fp32 (lora_merge) and compares with the
        edited weights: the session's current weights (fp32 engines) or base + sum of diffs (bf16/fp16 engines, whose current
        weights add storage rounding to the realised diffs; for src= the current weights must be the unedited base matching the
        manifest, else verify is skipped with a warning). verify = {max_abs_err, max_rel_err (error relative to the size of the
        change, ||merged - target|| / ||target - base||), reproduced: max_rel_err <= tol, which is loosened to 4 machine epsilons
        of dtype for bfloat16 / float16 adapters}. Cost: one SVD per dense edit on CPU (fp32; seconds for 2048 x 2048 blocks,
        tens of seconds for a whole 12288 x 4096 MLP matrix), one dense materialisation per touched parameter.
        Returns {path, r, lora_alpha, target_modules, modules, max_rel_err, n_keys, bytes, verify, vllm_flags, warnings}.
        vllm_flags is the server line to use: VLLM_ALLOW_RUNTIME_LORA_UPDATING=True vllm serve <model> --enable-lora
        --max-lora-rank <r rounded up to 1/8/16/32/64/128/256/320/512>, then POST /v1/load_lora_adapter
        {"lora_name", "lora_path"} (examples/vllm/vllm_eval.py does this and compares base / edit / control)."""
        self._need("backend", "edit_export_lora")
        from safetensors.torch import save_file

        from .engine import LabError

        if dtype not in DTYPES:
            raise LabError(f"dtype must be one of {sorted(DTYPES)}")
        if int(rank) < 1:
            raise LabError("rank must be >= 1")
        out_dir = Path(path)
        if (out_dir / "adapter_config.json").exists() and not overwrite:
            raise LabError(f"{out_dir}/adapter_config.json exists; pass overwrite=true")
        P = self._params()
        warnings = []
        if src is not None:
            sd = self._edit_dir(src)  # a relative name is under <workdir>/edits/ (see edit_export)
            man, edits, base_sha = self._lora_edits_from_dir(sd)
            source = {"edit_dir": str(sd.resolve()), "model": man["model"], "dtype": man["dtype"]}
            model_name, sess = man["model"], None
        else:
            sess = self._edit_sess(name) if name is not None else self._edit
            if sess is None:
                raise LabError("no edit session is active and no src= given; edit_begin / edit_import a session or pass src=<edit_export dir>")
            edits, base_sha = sess["edits"], dict(sess["base_sha"])
            source = {"session": sess["name"], "model": self.model_name, "dtype": self.dtype}
            model_name = self.model_name
        if not edits:
            raise LabError("the edit session has no edits")
        for e in edits:
            if not PARAM_RE.fullmatch(e["param"]):
                raise LabError(f"edit {e['id']} touches {e['param']}: LoRA export covers the per-layer projection matrices only "
                               f"(model.layers.<l>.<self_attn|mlp>.<q|k|v|o|gate|up|down>_proj.weight); export the session with edit_export instead")
            if e["param"] not in P:
                raise LabError(f"parameter {e['param']} does not exist on this server")

        # ---- per-edit factors, per-parameter concatenation
        by_param: dict[str, list] = {}
        for e in edits:
            by_param.setdefault(e["param"], []).append(e)
        facs, summ = {}, {}
        for p, es in by_param.items():
            out, inp = P[p].shape
            As, Bs, info = [], [], []
            for e in es:
                A, B, rel, k_tol = lora_factors(e, int(rank), float(tol))
                if rel > tol:
                    raise LabError(f"edit {e['id']} on {p} needs rank {k_tol} for tol {tol} (rank={int(rank)} gives rel_err {rel:.3g}); "
                                   f"pass rank={k_tol}")
                Af, Bf = lora_embed(A, B, e["rows"], e["cols"], out, inp)
                As.append(Af), Bs.append(Bf)
                info.append({"id": e["id"], "kind": e["kind"], "param": p, "shape": e["shape"], "rows": _short(e["rows"]),
                             "cols": _short(e["cols"]), "dense": "delta" in e, "k": int(A.shape[0]), "rel_err": float(rel)})
            A, B = torch.cat(As, 0), torch.cat(Bs, 1)
            tot = torch.zeros(out, inp)
            for e in es:
                tot[_ix(e["rows"], e["cols"], "cpu")] += _delta(e)
            nrm = float(tot.norm())
            rel_p = float((tot - B @ A).norm()) / nrm if nrm > 0 else 0.0
            facs[p] = (A, B)
            summ[p] = {"rank": int(A.shape[0]), "n_rank1": sum(not i["dense"] for i in info), "n_dense": sum(i["dense"] for i in info),
                       "rel_err": rel_p, "rows_touched": len({i for e in es for i in self._lora_idx(e["rows"], out)}),
                       "cols_touched": len({i for e in es for i in self._lora_idx(e["cols"], inp)}), "edits": info}
            del tot
        r = max(A.shape[0] for A, _ in facs.values())
        targets = sorted({PARAM_RE.fullmatch(p).group(3) for p in facs})
        untouched = []
        if pad_untouched:
            untouched = [p for p in P if (m := PARAM_RE.fullmatch(p)) and m.group(3) in targets and p not in facs]
        sd = lora_state_dict(facs, r, untouched, {p: list(P[p].shape) for p in untouched})
        sd = {k: v.to(DTYPES[dtype]).contiguous() for k, v in sd.items()}
        out_dir.mkdir(parents=True, exist_ok=True)
        save_file(sd, str(out_dir / "adapter_model.safetensors"), metadata={"format": "pt"})
        peft_lora_config(model_name, r, targets).save_pretrained(str(out_dir))  # adapter_config.json, written by peft
        cf = out_dir / "adapter_config.json"  # peft writes target_modules from a set (hash-ordered): sort it so the file is deterministic
        cj = json.loads(cf.read_text())
        cj["target_modules"] = sorted(cj["target_modules"])
        cf.write_text(json.dumps(cj, indent=2, sort_keys=True) + "\n")
        max_rel = max(s["rel_err"] for s in summ.values())
        r_pow2 = _rank_pow2(r)
        if r_pow2 is None:
            warnings.append(f"r={r} exceeds the largest --max-lora-rank vLLM accepts ({VLLM_RANKS[-1]})")
        if dtype != "float32":
            warnings.append(f"adapter tensors are {dtype}: factor rounding adds ~{EPS[dtype]:.1e} relative error to the merged weights")
        man_out = {"format": FORMAT, "source": {**source, "edits": [i for s in summ.values() for i in s["edits"]]}, "r": r, "lora_alpha": r,
                   "modules": {_mod(p)[len("base_model.model."):]: {k: v for k, v in s.items() if k != "edits"} for p, s in summ.items()},
                   "max_rel_err": max_rel, "pad_untouched": bool(pad_untouched),
                   "files": {f: _sha_file(out_dir / f) for f in ("adapter_config.json", "adapter_model.safetensors")},
                   "base_sha256": base_sha, "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
        (out_dir / "lab_lora_manifest.json").write_text(json.dumps(man_out, indent=1))

        # ---- verify: reload, merge, compare
        ver = None
        if verify:
            ver = self._lora_verify(out_dir, sess, edits, by_param, base_sha, dtype, float(tol), warnings)
        res = {"path": str(out_dir.resolve()), "r": r, "lora_alpha": r, "target_modules": targets,
               "modules": man_out["modules"], "max_rel_err": max_rel, "n_keys": len(sd),
               "bytes": (out_dir / "adapter_model.safetensors").stat().st_size, "verify": ver,
               "vllm_flags": f"--enable-lora --max-lora-rank {r_pow2 if r_pow2 else r}", "warnings": warnings}
        return res

    @staticmethod
    def _lora_idx(sp, n: int):
        return range(n) if sp is None else range(sp["start"], sp["end"]) if isinstance(sp, dict) else sp

    def _lora_verify(self, out_dir, sess, edits, by_param, base_sha, dtype, tol, warnings):
        P = self._params()
        if sess is not None:
            base = sess["base"]
        else:  # src form: the current weights must be the exported base
            bad = [p for p in by_param if _sha(P[p]) != base_sha[p]]
            if bad:
                warnings.append(f"verify skipped: current weights of {bad[0]} (+{len(bad) - 1} more) differ from the exported base "
                                f"(edit_rollback first)")
                return None
            base = {p: P[p].detach().cpu() for p in by_param}
        merged = lora_merge(str(out_dir), base)
        tol_eff = max(tol, 4 * EPS[dtype]) if dtype != "float32" else tol
        max_abs = max_rel = 0.0
        ok, zero = True, []
        for p, es in by_param.items():
            T = base[p].float().clone()
            for e in es:
                ix = _ix(e["rows"], e["cols"], "cpu")
                T[ix] += _delta(e)
            if sess is not None and self.dtype == "float32":
                T = P[p].detach().cpu().float()  # fp32: compare with the weights themselves
            err = float((merged[p] - T).abs().max())
            chg = float((T - base[p].float()).norm())
            max_abs = max(max_abs, err)
            if chg > 0:
                rel = float((merged[p] - T).norm()) / chg
                max_rel, ok = max(max_rel, rel), ok and rel <= tol_eff
            else:  # edits cancel (net change 0): no relative scale, so judge the absolute error against the weight scale
                zero.append(p)
                ok = ok and err <= tol_eff * max(float(base[p].float().abs().max()), 1.0)
        if zero:
            warnings.append(f"net change of {zero[0]} (+{len(zero) - 1} more) is exactly zero: its error is judged absolutely "
                            f"(max_abs_err <= tol * max(|base|, 1)) and not counted in max_rel_err")
        return {"max_abs_err": max_abs, "max_rel_err": max_rel, "reproduced": bool(ok), "tol": tol_eff, "zero_change_params": zero,
                "against": "current weights" if sess is not None and self.dtype == "float32" else "base + sum of diffs",
                "n_params": len(by_param)}
