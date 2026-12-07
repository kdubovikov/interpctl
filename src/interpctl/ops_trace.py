"""nnsight escape hatch and per-step interventions during generation (feature 6)."""

from __future__ import annotations

import contextlib
import io
import linecache
import traceback
from types import SimpleNamespace

import numpy as np
import torch


def _jsonable(x, depth=0):
    """Convert tensors / numpy / nested containers to JSON types; big arrays must go through save_array."""
    from .engine import LabError

    if isinstance(x, torch.Tensor):
        x = x.detach().float().cpu().numpy()
    if isinstance(x, np.ndarray):
        if x.size > 10000:
            raise LabError(f"result contains an array of {x.size} elements; save it with save_array(arr, stem) and return the path")
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, dict):
        return {str(k): _jsonable(v, depth + 1) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v, depth + 1) for v in x]
    if x is None or isinstance(x, (bool, int, float, str)):
        return x
    raise LabError(f"result is not JSON-serialisable: {type(x).__name__}")


class TraceOps:
    """Mixin for Engine (see engine.py for helpers: _pos, _forward, _with_ivs, _cached, _eval_metric, ...)."""

    allow_trace = False  # set by `serve --allow-trace`
    _ns_model = None
    _trace_n = 0

    def _nnsight(self):
        """The nnsight wrapper of the loaded model that `trace` snippets get as `model`: the engine's own (nnterp's StandardizedTransformer
        for HF families, nnsight.NNsight for fla models), around the same weights."""
        return self.nn

    def op_trace(self, code: str, ctx: str | None = None, text: str | None = None):
        """Escape hatch: run a Python snippet against an nnsight wrapper of the loaded model. Returns {"result": ..., "stdout": ...}.
        The snippet sees: model (nnsight TransformersModel around the same HF weights: `with model.trace(input_ids): h =
        model.model.layers[3].output.save()`; layer output may be a tensor or a tuple depending on the transformers version, so check),
        eng (this Engine: helpers like eng._cached, eng._forward, eng.ctx), torch, np, ids(ctx_name) -> list of token ids,
        input_ids (LongTensor [1, T] on the model's device, set when ctx= or text= is given), save_array(arr, stem) -> path of a .npy in
        <workdir>/arrays, and it MUST assign `result` (JSON-serialisable; tensors/arrays up to 10000 elements are converted, bigger
        ones, e.g. full-vocab logits (151k), must be sliced or go through save_array). print() output is returned as `stdout` (first 4000 chars). Runs under torch.inference_mode.
        Residual convention: layer l output = engine's resid at layer l (pre final norm).
        SECURITY/COST: runs arbitrary code in the server process (it can read files, edit weights, kill the server); it cannot be
        time-limited or interrupted, and a snippet that edits weights/hooks bypasses the journal's weight-edit tracking. Only for
        trusted agents; the server must be started with `serve --allow-trace`, otherwise this op raises LabError. The code is
        journaled with the call. The first call builds the nnsight wrapper (a few seconds). Prefer the engine's ops when one exists."""
        from .engine import LabError

        if not self.allow_trace:
            raise LabError("trace is disabled: start the server with `interpctl serve --allow-trace` (it runs arbitrary code in the server process)")
        if ctx is not None and text is not None:
            raise LabError("pass ctx or text, not both")
        model = self._nnsight()
        env = {"model": model, "eng": self, "torch": torch, "np": np,
               "ids": lambda name: list(self._get_ctx(name)["ids"]),
               "save_array": lambda arr, stem: self._save(arr.detach().float().cpu().numpy() if isinstance(arr, torch.Tensor) else np.asarray(arr), stem)}
        if ctx is not None or text is not None:
            row = list(self._get_ctx(ctx)["ids"]) if ctx is not None else self._enc(text)
            env["input_ids"] = torch.tensor([row], device=self.device)
        TraceOps._trace_n += 1
        fn = f"<lab-trace-{TraceOps._trace_n}>"
        linecache.cache[fn] = (len(code), None, code.splitlines(True), fn)  # nnsight reads `with` blocks from source
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                exec(compile(code, fn, "exec"), env)
        except Exception as e:
            tb = "".join(traceback.format_exception(type(e), e, e.__traceback__))[-1200:]
            raise LabError(f"trace code failed: {type(e).__name__}: {e}\n{tb}") from e
        finally:
            linecache.cache.pop(fn, None)
        if "result" not in env:
            raise LabError("the snippet did not set `result`")
        res = {"result": _jsonable(env["result"])}
        if out.getvalue():
            res["stdout"] = out.getvalue()[:4000]
        return res

    def _gen_ivs(self, c: dict, ivs: list | None, every_step: bool):
        """Resolve ivs for generation: returns (resolved ivs with ctx_pos/ctx_val, per-iv new-token range or None)."""
        from .engine import LabError

        cleaned, news = [], []
        for iv in ivs or []:
            iv = dict(iv)
            kind = iv.get("kind")
            spec = iv.get("pos", "all" if kind == "steer" else "decision")
            new = iv.pop("new", None)
            if spec == "new":
                iv["pos"], new = [], (True if new is None else new)
            elif new is None:
                new = spec == "all" and kind not in ("patch", "subpatch", "kernel")
            if new is True:
                new = [0, 10**9]
            if new and kind in ("patch", "subpatch", "kernel"):
                raise LabError("patch/subpatch/kernel ivs copy values at context positions and have no meaning for generated tokens; use steer/ablate/scale")
            if new and (not isinstance(new, (list, tuple)) or len(new) != 2):
                raise LabError("new must be true, false, or [start, end) in new-token indices")
            cleaned.append(iv)
            news.append((int(new[0]), int(new[1])) if new and every_step else None)
        riv = self._resolve_ivs(c, cleaned)
        for r in riv:
            r["ctx_pos"], r["ctx_val"] = None if r["pos_t"] is None else r["pos_t"].long(), r.get("val")  # (a delta iv with pos 'all' has none: every position)
        return riv, news

    def op_generate(self, ctx: str, n: int = 40, ivs: list | None = None, every_step: bool = True, metric_each_step: dict | None = None):
        """Greedy generation (KV cache, stops at EOS / <|im_end|>) with interventions that also act on the GENERATED tokens, unlike
        run(generate=N), which edits only the prompt prefill. Returns {"text", "tokens", "n_new", "stopped", "metric_each_step"?}.
        Position mapping: ivs use the usual specs for context positions. The k-th generated token (k=0 is the first one) is fed
        back to the model at absolute position T+k (T = context length), and the residual there is what a steer at that position edits
        (it shapes the prediction of token k+1 and, via the KV cache, everything after). Token 0 itself is predicted from the context's
        last token, so it is covered by pos "decision"/"all", not by 'new'. The last generated token is never fed back, so it is never
        edited. Which ivs reach new tokens: pos="all" (the steer default) -> all context positions AND every new token; pos="new" ->
        new tokens only; any iv may set "new": true | false | [start, end) (half-open, new-token indices) to override;
        pos "decision"/span/list -> context only unless new is given. patch and subpatch ivs never apply to new tokens (error if forced).
        every_step=False applies ivs to the prompt only and equals engine._generate (same output as run(generate=N)).
        metric_each_step: per-step trace of the model's state while it writes, either {"a": " Yes", "b": " No"} -> logp(first token
        of a) - logp(first token of b) of the next-token distribution at each step (no suffix: nothing is appended), or {"probe": dir,
        "layer": l} -> projection of resid[l] (after interventions) at the position being processed onto the unit direction. Entry k
        is the state that produces generated token k (entry 0 = last context token). Cost: one prefill plus one 1-token forward per
        new token, same as plain generation; hooks stay installed for the whole loop. Caveats: mean ivs with pos "all" also replace activations at every new token; the readout metric uses FIRST tokens only (it can differ from the context metric when a/b are multi-token); steering during decoding is strong
        (it acts at every step), so alpha that is harmless on the prompt alone can derail the text; bf16 argmax can flip near ties."""
        self._need("generate", "generate")
        from .engine import LabError

        c, n = self._get_ctx(ctx), int(n)
        riv, news = self._gen_ivs(c, ivs, bool(every_step))
        ms, probe = metric_each_step, None
        if ms:
            if not isinstance(ms, dict) or ms.get("suffix"):
                raise LabError("metric_each_step must be {'a':..,'b':..} (first tokens, no suffix) or {'probe': dir, 'layer': l}")
            if "probe" in ms:
                v = self._dir(ms["probe"]).float()
                probe = ((v / v.norm()).to(self.device), int(ms["layer"]))
            else:
                ab = (self._enc(ms["a"])[0], self._enc(ms["b"])[0])
        stop = self._stop_ids()
        new, vals, st = [], [], {"stopped": False}

        def pos(p):  # hf_linear has no attention layer to size the cache: positions are explicit (prefill: p=0 -> arange)
            if self.arch.family != "hf_linear":
                return {}
            return {"position_ids": (torch.arange(len(c["ids"])) if p == 0 else torch.tensor([p]))[None].to(self.device)}

        def phase(k):  # k=None: prefill; else the 1-token forward that feeds generated token k (local position 0)
            for r, nw in zip(riv, news):
                if k is None:
                    r["pos_t"] = r["ctx_pos"]
                    if r["ctx_val"] is not None:
                        r["val"] = r["ctx_val"]
                else:
                    on = nw is not None and nw[0] <= k < nw[1]
                    r["pos_t"] = torch.zeros(1 if on else 0, dtype=torch.long)
                    if r["kind"] in ("patch", "subpatch", "kernel") and r["ctx_val"] is not None:
                        r["val"] = r["ctx_val"][:0]

        got = {"resid": {}}

        def step(**kw):  # one trace with the current phase's ivs (hooks-free: nnrun applies them in forward order); logits_to_keep=1
            from . import nnrun

            o = nnrun.forward(self, nnrun.plan(self, [riv], {"resid": [probe[1]]} if probe else None, got), attention_mask=self._cache_mask(None),
                              use_cache=True, **kw)
            return SimpleNamespace(logits=self._logits(o["last_hidden_state"][:, -1:]), past_key_values=o["past_key_values"])
        with self._forward_scope([riv]):  # one forward count for the whole generation, the kernel ivs stay set for every step
            phase(None)
            out = step(input_ids=torch.tensor([c["ids"]], device=self.device), **pos(0))
            for k in range(n):
                lg = out.logits[0, -1]
                if probe:
                    vals.append(float(got["resid"][probe[1]][0, -1].to(self.device) @ probe[0]))  # after the ivs: sees interventions
                elif ms:
                    lp = torch.log_softmax(lg.float(), -1)
                    vals.append(float(lp[ab[0]] - lp[ab[1]]))
                nxt = int(lg.argmax())
                if nxt in stop:
                    st["stopped"] = True
                    break
                new.append(nxt)
                if k == n - 1:
                    break
                phase(k)
                out = step(input_ids=torch.tensor([[nxt]], device=self.device), past_key_values=out.past_key_values,
                           **pos(len(c["ids"]) + k))
        res = {"text": self.tok.decode(new), "tokens": [self.tok.decode([t]) for t in new], "n_new": len(new),
               "stopped": st["stopped"], "every_step": bool(every_step)}
        if ms:
            res["metric_each_step"] = vals
        return res
