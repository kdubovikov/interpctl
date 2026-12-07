"""Ops for verbalize (Patchscopes reader=self, activation-oracle reader=oracle)."""
from __future__ import annotations

import torch

DEFAULT_PROMPT = "cat -> cat; 1135 -> 1135; hello -> hello; ?"
ORACLE_PROMPT = "What does this activation encode? ?"


class VerbalizeOps:
    def _vb_adapter(self, adapter: str):
        """Load a PEFT adapter around self.hf (disabled), return the PeftModel. Needs `peft`. op_verbalize unloads it after
        the call. peft injects its LoRA wrappers before it loads the weights, so a failed load (e.g. an adapter for another
        model) restores every module it replaced before raising."""
        from .engine import LabError

        try:
            from peft import PeftModel
        except ImportError as e:
            raise LabError("reader=oracle needs the `peft` package (pip install peft)") from e
        before = [(m, dict(m._modules)) for m in self.hf.modules()]
        try:
            pm = PeftModel.from_pretrained(self.hf, adapter, adapter_name="vb")
        except Exception as e:  # bad repo/path/format/shapes: the user's mistake
            for m, kids in before:
                m._modules.clear()
                m._modules.update(kids)
            self.hf.__dict__.pop("peft_config", None)  # set by peft's injection before the weights are loaded
            raise LabError(f"cannot load adapter {adapter!r}: {e}") from e
        pm.base_model.disable_adapter_layers()
        self._vb_pm = pm  # live only during the call
        return pm

    def op_verbalize(self, ctx: str, layer: int, pos="decision", reader: str = "self", prompt: str | None = None,
                     target_layer: int | None = None, n: int = 24, adapter: str | None = None, seed: int = 0):
        """Patchscopes / activation oracle read-out. Takes the residual of (ctx, layer, pos), writes it into the final
        token of an inspection prompt at target_layer (default layer) and greedy-generates n tokens. reader=self uses
        the model as is (default prompt: few-shot identity); reader=oracle runs the same read with the PEFT adapter
        `adapter` enabled only for this call. Returns {text, control_text, reader, src, target_layer}; control_text is
        the same read with a random residual of the same norm (seeded)."""
        from .engine import LabError

        c = self._get_ctx(ctx)
        layer, tl = int(layer), int(layer if target_layer is None else target_layer)
        for l in (layer, tl):
            if not 0 <= l < self.L:
                raise LabError(f"layer {l} out of range 0..{self.L - 1}")
        if reader not in ("self", "oracle"):
            raise LabError(f"reader must be 'self' or 'oracle', got {reader!r}")
        if reader == "oracle" and not adapter:
            raise LabError("reader=oracle needs adapter= (an HF repo or local path in PEFT format)")
        if reader == "self" and adapter:
            raise LabError("adapter= only applies to reader=oracle")
        sp = self._pos(c, pos)
        if len(sp) != 1:
            raise LabError(f"verbalize reads one position; pos {pos!r} gave {len(sp)}")
        p = sp[0]
        if prompt is None:
            prompt = DEFAULT_PROMPT if reader == "self" else ORACLE_PROMPT
        ids = self._enc(prompt)
        if not ids:
            raise LabError("empty prompt")
        pm = self._vb_adapter(adapter) if reader == "oracle" else None
        # the source is the context cut after pos: causal, so its residual at pos is the original's
        src = "_vb_src"
        while src in self.ctx:  # never touch a user's context
            src += "_"
        dst = {"name": "_vb_dst", "ids": ids, "text": prompt, "spans": {}, "metric": None}
        self.ctx[src] = {"name": src, "ids": list(c["ids"][: p + 1]), "text": c["text"], "spans": {}, "metric": None}
        try:
            iv = {"kind": "patch", "src": src, "layer": tl, "src_layer": layer, "pos": "decision"}
            riv = self._resolve_ivs(dst, [iv])  # the source residual is read with the adapter still disabled
            g = torch.Generator().manual_seed(int(seed))
            val = riv[0]["val"]
            rnd = torch.randn(val.shape, generator=g)
            ctl = [dict(riv[0], val=(rnd * (val.float().norm().cpu() / rnd.norm())).to(val.device))]
            if pm is not None:
                pm.set_adapter("vb")
                pm.base_model.enable_adapter_layers()
            text = self._generate(dst, riv, n)
            control = self._generate(dst, ctl, n)
        finally:
            if pm is not None:  # remove the LoRA wrappers so parameter names are as before the call, on every exit path
                pm.base_model.disable_adapter_layers()
                pm.unload()
                self.__dict__.pop("_vb_pm", None)
            self._drop_cache(src)
            self.ctx.pop(src, None)
        return {"text": text, "control_text": control, "reader": reader, "src": [ctx, layer, p], "target_layer": tl}
