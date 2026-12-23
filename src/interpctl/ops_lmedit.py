"""Ops for editing facts into an LM: read the MLP 'key' (down_proj input) at a subject token, whiten it against a registered
covariance, and score next-token candidates. Vectors come back inline (base64 float32) so a client that is not on the server's
filesystem (the cluster case) can use them; `register=` keeps them on the server for edit_apply."""
from __future__ import annotations

import base64

import numpy as np
import torch


def _b64(x: torch.Tensor) -> str:
    return base64.b64encode(x.detach().float().cpu().contiguous().numpy().astype("<f4").tobytes()).decode()


class LmEditOps:
    def _last_token_pos(self, text: str, sub: str):
        """Token index of the last token of the LAST occurrence of `sub` in `text`, and the input ids."""
        from .engine import LabError

        enc = self.tok(text, return_offsets_mapping=True, add_special_tokens=False, return_tensors="pt")
        start = text.rfind(sub)
        if start < 0:
            raise LabError(f"{sub!r} does not occur in the text")
        end = start + len(sub)
        idx = [i for i, (a, b) in enumerate(enc["offset_mapping"][0].tolist()) if b > start and a < end]
        return idx[-1], enc["input_ids"].to(self.device)

    def _mlp_in(self, layer: int, ids, pos=None) -> torch.Tensor:
        """Input of layer `layer`'s down_proj ([T, intermediate], or its row `pos`) under the CURRENT weights."""
        got = {}
        mlp = self._mlp(layer)
        if not hasattr(mlp, "down_proj"):  # RWKV-7's channel mix (key / value), Mamba2 (no MLP: refused by _mlp)
            from .engine import LabError

            raise LabError(f"layer {layer}'s MLP ({type(mlp).__name__}) has no down_proj; mlp_cov / mlp_key read the gated MLP's "
                           "down_proj input. Use the mlp site (patch_sweep site=mlp / dir_diffmeans site=mlp)")
        from . import nnrun

        with torch.no_grad():
            x = nnrun.read_input(self, mlp.down_proj, input_ids=ids)
        if x is not None:
            got["x"] = x[0]
        if "x" not in got:  # fla's GatedMLP runs a fused swiglu_linear with down_proj.weight, never calling the module
            from .engine import LabError

            raise LabError(f"layer {layer}'s MLP never calls its down_proj module (fused MLP kernel, e.g. fla GatedMLP), so its "
                           "input cannot be read here. Use the mlp site (patch_sweep site=mlp / dir_diffmeans site=mlp)")
        return got["x"] if pos is None else got["x"][pos]

    def op_mlp_cov(self, name: str, layer: int, texts: list, lam: float = 0.1):
        """Estimate the second moment C of layer `layer`'s down_proj input over every token of `texts` (list of strings) and
        register (C + lam * mean(diag C) * I)^-1 under `name` for mlp_key(cov=name) (and C itself for edit_lstsq(cov=name)). C describes which key directions ordinary text
        already uses; a key whitened by it changes little on other inputs. Cost: one forward per text plus one dim x dim inverse
        (6144 for Qwen3-1.7B: seconds on a GPU, ~20 s on a CPU). Returns the token count."""
        from .engine import LabError

        if not texts:
            raise LabError("texts is empty")
        C, n = None, 0
        for t in texts:
            ids = self.tok(t, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
            x = self._mlp_in(layer, ids).double()
            C = x.T @ x if C is None else C + x.T @ x
            n += x.shape[0]
        C = C / n
        Cinv = torch.linalg.inv(C + float(lam) * float(C.diagonal().mean()) * torch.eye(C.shape[0], dtype=C.dtype)).float()
        # C itself (the undamped second moment, float32) is kept for edit_lstsq(cov=), which solves against C directly
        self.__dict__.setdefault("_covs", {})[name] = {"layer": int(layer), "Cinv": Cinv, "C": C.float(), "tokens": n, "lam": float(lam)}
        return {"name": name, "layer": int(layer), "tokens": n, "dim": int(C.shape[0]), "lam": float(lam)}

    def op_mlp_key(self, layer: int, text: str, subject: str | None = None, prefixes: list | None = None, cov: str | None = None,
                   register: str | None = None):
        """The input of layer `layer`'s MLP down_proj (act(gate(x)) * up(x), length = intermediate size) at the last token
        of `subject` in `text`, under the CURRENT weights. This is the 'key' k of that token: a rank-1 edit
        W += alpha * u v^T with v = k / (k.k) changes the layer's output on exactly this key by alpha * u.
        prefixes=[..]: also run `p + text` for each prefix p (use "" for the bare text) and average the keys.
        cov=<name from mlp_cov>: return v = Cinv k / (k . Cinv k) instead of k (so v . k = 1).
        register=<name>: keep the returned vector on the server as a direction usable as edit_apply u= / v=.
        Returns vec_b64 (little-endian float32; numpy: np.frombuffer(base64.b64decode(s), '<f4')), its norm and the token index.
        Without `subject` it saves the keys of every token of `text` as a [T, intermediate] .npy on the server (path returned) and
        returns no vector. Cost: one forward per prefix."""
        from .engine import LabError

        if subject is None:
            ids = self.tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
            k = self._mlp_in(layer, ids)
            return {"tokens": ids.shape[1], "dim": int(k.shape[1]), "k_path": self._save(k.numpy(), f"mlp_keys_L{layer}")}
        ks = []
        for p in (prefixes if prefixes else [""]):
            pos, ids = self._last_token_pos(p + text, subject)
            ks.append(self._mlp_in(layer, ids, pos))
        k = torch.stack(ks).mean(0)
        out = {"token_index": pos, "token": self.tok.decode(ids[0, pos]), "dim": int(k.numel())}
        if cov is not None:
            c = self.__dict__.get("_covs", {}).get(cov)
            if c is None or c["layer"] != int(layer):
                raise LabError(f"no covariance {cov!r} for layer {layer}; run mlp_cov first")
            v = c["Cinv"] @ k
            k = v / (v @ k)
        out["norm"] = float(k.norm())
        out["vec_b64"] = _b64(k)
        if register:
            self.dirs[register] = {"vec": k.float(), "how": f"mlp_key L{layer} {subject!r} cov={cov}", "norm": float(k.norm())}
            out["registered"] = register
        out["k_path"] = self._save(k.numpy(), f"mlp_key_L{layer}")
        return out

    def op_cand_logprobs(self, prompt: str, candidates: list):
        """Log-probabilities of the first token of each candidate continuation after `prompt` (full-vocab log-softmax,
        current weights), plus the argmax among the candidates."""
        ids = self.tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
        with torch.no_grad():
            lg = self.hf(ids).logits[0, -1].float().log_softmax(-1).cpu()
        t = [self.tok.encode(c, add_special_tokens=False)[0] for c in candidates]
        lp = [round(float(lg[i]), 3) for i in t]
        return {"logprob": lp, "argmax": candidates[int(np.argmax(lp))]}

    def op_unembed_dir(self, name: str, tokens: list, minus: list | None = None):
        """Register a residual-stream direction: mean unembedding row of `tokens` minus mean of `minus` (strings, first token of
        each is used). Adding it to the final residual raises those tokens' logits relative to the others. Returns its norm."""
        def rows(ts):
            ids = [self.tok.encode(t, add_special_tokens=False)[0] for t in ts]
            WU = self.W_U.float().cpu()
            return (WU[:, ids] if WU.shape[0] == self.d else WU[ids].T).mean(1)
        v = rows(tokens) - (rows(minus) if minus else 0.0)
        self.dirs[name] = {"vec": v, "how": f"unembed {tokens} - {minus}", "unembed": True, "norm": float(v.norm())}
        return {"name": name, "norm": float(v.norm()), "dim": int(v.numel())}
