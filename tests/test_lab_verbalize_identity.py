"""Checks for verbalize: src_layer hook bit-identity, the source residual against the
full context, the read against `run generate=`, the control's norm, engine state after the call, and the oracle adapter
toggling (with a fake `peft` module, since the real one is not installed)."""
import sys
import types

import pytest
import torch

from interpctl._util import MOCK_MODEL

TEXT = "The capital of France is Paris and the river is the Seine."
PROMPT = "cat -> cat; 1135 -> 1135; hello -> hello; ?"


@pytest.fixture(scope="module")
def eng(tmp_path_factory):
    pytest.importorskip("transformers")
    from interpctl.engine import Engine

    try:
        e = Engine(MOCK_MODEL, device="cpu", workdir=str(tmp_path_factory.mktemp("labr")))
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")
    e.call("ctx_add", {"name": "src", "text": TEXT, "spans": {"word": [3, 4]}})
    e.call("ctx_add", {"name": "dst", "text": PROMPT})
    return e


def _capture_generate(eng, monkeypatch):
    calls = []
    orig = eng._generate

    def spy(c, riv, n):
        calls.append({"ids": list(c["ids"]), "riv": [dict(r) for r in riv], "n": n})
        return orig(c, riv, n)
    monkeypatch.setattr(eng, "_generate", spy)
    return calls


def test_src_layer_default_is_bit_identical(eng):
    c = eng.ctx["dst"]
    for l in range(eng.L):
        a = eng._resolve_ivs(c, [{"kind": "patch", "src": "src", "layer": l}])[0]["val"]
        b = eng._resolve_ivs(c, [{"kind": "patch", "src": "src", "layer": l, "src_layer": l}])[0]["val"]
        assert torch.equal(a, b)
        assert torch.equal(a, eng._cached("src", "resid", l)[-1:].to(a.device))
    for sl in range(eng.L):  # src_layer reads exactly the cached source at that layer, whatever the write layer
        v = eng._resolve_ivs(c, [{"kind": "patch", "src": "src", "layer": 0, "src_layer": sl}])[0]
        assert v["layer"] == 0 and torch.equal(v["val"], eng._cached("src", "resid", sl)[-1:].to(v["val"].device))


def test_source_value_equals_full_context_residual(eng, monkeypatch):
    calls = _capture_generate(eng, monkeypatch)
    T = len(eng.ctx["src"]["ids"])
    for layer, pos, p in ((0, 0, 0), (1, 4, 4), (2, -1, T - 1), (3, "decision", T - 1), (1, {"span": "word"}, 3)):
        calls.clear()
        r = eng.call("verbalize", {"ctx": "src", "layer": layer, "pos": pos, "target_layer": 1, "n": 2})
        assert r["src"] == ["src", layer, p] and r["target_layer"] == 1
        real, ctl = calls
        assert real["ids"] == eng._enc(PROMPT) and real["n"] == 2
        rv = real["riv"][0]
        assert rv["kind"] == "patch" and rv["layer"] == 1 and rv["pos_t"].tolist() == [len(real["ids"]) - 1]
        ref = eng._cached("src", "resid", layer)[p]  # the original context, uncut
        assert torch.allclose(rv["val"].float().cpu(), ref, atol=1e-4, rtol=1e-4)
        # control: same slot, same layer, same norm, different direction
        cv = ctl["riv"][0]
        assert cv["layer"] == 1 and cv["pos_t"].tolist() == rv["pos_t"].tolist()
        assert torch.allclose(cv["val"].float().norm(), rv["val"].float().norm(), rtol=1e-4)
        cos = torch.nn.functional.cosine_similarity(cv["val"].float().flatten(), rv["val"].float().flatten(), 0)
        assert abs(float(cos)) < 0.5


def test_decision_read_equals_run_generate(eng):
    """Independent path: the plain `run generate=` op with a full-context patch (no cut context)."""
    for layer, tl in ((1, 1), (2, 0), (0, 3)):
        r = eng.call("verbalize", {"ctx": "src", "layer": layer, "target_layer": tl, "n": 6})
        ref = eng.call("run", {"ctx": "dst", "generate": 6, "topk": 1,
                               "ivs": [{"kind": "patch", "src": "src", "layer": tl, "src_layer": layer, "pos": "decision"}]})
        assert r["text"] == ref["generation"]


def test_engine_state_untouched(eng):
    before = (set(eng.ctx), set(eng.cache), dict(eng.dirs), {k: list(v["ids"]) for k, v in eng.ctx.items()})
    eng.call("verbalize", {"ctx": "src", "layer": 2, "pos": 2, "n": 3})
    after = (set(eng.ctx), set(eng.cache), dict(eng.dirs), {k: list(v["ids"]) for k, v in eng.ctx.items()})
    assert before == after
    # the cache still answers for the real contexts afterwards
    base = eng.call("run", {"ctx": "dst", "topk": 3})["top_next"]
    assert base == eng.call("run", {"ctx": "dst", "topk": 3})["top_next"]


def test_user_context_named_like_scratch_survives(eng):
    eng.call("ctx_add", {"name": "_vb_src", "text": "user owned context"})
    ids = list(eng.ctx["_vb_src"]["ids"])
    eng.call("verbalize", {"ctx": "src", "layer": 1, "n": 2})
    assert "_vb_src" in eng.ctx and eng.ctx["_vb_src"]["ids"] == ids, "verbalize clobbered a user context"
    eng.ctx.pop("_vb_src", None)
    eng._drop_cache("_vb_src")


def test_verbalize_on_scratch_named_ctx(eng):
    """Reading from a context whose name collides with the scratch name must still read that context."""
    eng.call("ctx_add", {"name": "_vb_src", "text": TEXT})
    try:
        r = eng.call("verbalize", {"ctx": "_vb_src", "layer": 1, "n": 3})
        assert r["text"] == eng.call("verbalize", {"ctx": "src", "layer": 1, "n": 3})["text"]
    finally:
        eng.ctx.pop("_vb_src", None)
        eng._drop_cache("_vb_src")


def test_n_zero_and_slot_is_last_token(eng, monkeypatch):
    r = eng.call("verbalize", {"ctx": "src", "layer": 1, "n": 0})
    assert r["text"] == "" and r["control_text"] == ""
    calls = _capture_generate(eng, monkeypatch)
    eng.call("verbalize", {"ctx": "src", "layer": 1, "prompt": "Explain: X", "n": 1})
    ids = eng._enc("Explain: X")
    assert calls[0]["ids"] == ids and calls[0]["riv"][0]["pos_t"].tolist() == [len(ids) - 1]


def test_more_errors(eng):
    from interpctl.engine import LabError

    for bad in ({"layer": 1, "pos": "word2"}, {"layer": 1, "pos": [1, 2]}, {"layer": -1}, {"layer": eng.L},
                {"layer": 1, "target_layer": eng.L}):
        with pytest.raises(LabError):
            eng.call("verbalize", {"ctx": "src", **bad})
    assert "src" in eng.ctx and "_vb_src" not in eng.ctx


def test_docstring_and_signature(eng):
    import inspect

    h = eng.ops_help()["verbalize"]
    assert "control_text" in h and "target_layer" in h
    params = list(inspect.signature(eng.op_verbalize).parameters)
    assert params[:3] == ["ctx", "layer", "pos"] and {"reader", "prompt", "target_layer", "n", "adapter", "seed"} <= set(params)


class _FakeBase:
    def __init__(self, log):
        self.log, self.on = log, True

    def enable_adapter_layers(self):
        self.on = True
        self.log.append("on")

    def disable_adapter_layers(self):
        self.on = False
        self.log.append("off")


@pytest.fixture
def fake_peft(monkeypatch):
    log, loads = [], []

    class PeftModel:
        @classmethod
        def from_pretrained(cls, model, path, adapter_name="default"):
            if "bad" in path:
                raise ValueError("not an adapter")
            loads.append(path)
            pm = cls()
            pm.base_model = _FakeBase(log)
            pm.active = adapter_name
            return pm

        def load_adapter(self, path, adapter_name):
            if "bad" in path:
                raise ValueError("not an adapter")
            loads.append(path)

        def set_adapter(self, name):
            self.active = name

        def unload(self):
            log.append("unload")
    mod = types.ModuleType("peft")
    mod.PeftModel = PeftModel
    monkeypatch.setitem(sys.modules, "peft", mod)
    return log, loads


def test_oracle_toggles_adapter_only_around_generation(eng, fake_peft, monkeypatch):
    log, loads = fake_peft
    eng.__dict__.pop("_vb_adapters", None); eng.__dict__.pop("_vb_pm", None)
    seen = []
    orig = eng._generate

    def spy(c, riv, n):
        seen.append(eng.__dict__.get("_vb_pm") and eng._vb_pm.base_model.on)
        return orig(c, riv, n)
    monkeypatch.setattr(eng, "_generate", spy)
    s = eng.call("verbalize", {"ctx": "src", "layer": 1, "n": 4})
    seen.clear()
    o = eng.call("verbalize", {"ctx": "src", "layer": 1, "n": 4, "reader": "oracle", "adapter": "A", "prompt": PROMPT})
    assert seen == [True, True] and log[-2:] == ["off", "unload"] and "_vb_pm" not in eng.__dict__
    assert o["reader"] == "oracle" and o["text"] == s["text"]  # the fake adapter changes nothing
    eng.call("verbalize", {"ctx": "src", "layer": 1, "n": 2, "reader": "oracle", "adapter": "A"})
    assert loads == ["A", "A"]  # unloaded after each call (keeps parameter names intact), so loaded per call

    def boom(c, riv, n):
        raise RuntimeError("gen failed")
    monkeypatch.setattr(eng, "_generate", boom)
    with pytest.raises(RuntimeError):
        eng.call("verbalize", {"ctx": "src", "layer": 1, "n": 2, "reader": "oracle", "adapter": "A"})
    assert "_vb_pm" not in eng.__dict__ and log[-1] == "unload" and "_vb_src" not in eng.ctx
    assert not [k for k in eng.cache if k[0] == "_vb_src"]
    eng.__dict__.pop("_vb_adapters", None); eng.__dict__.pop("_vb_pm", None)


def test_oracle_bad_adapter_is_laberror(eng, fake_peft):
    from interpctl.engine import LabError

    with pytest.raises(LabError, match="cannot load adapter"):
        eng.call("verbalize", {"ctx": "src", "layer": 1, "reader": "oracle", "adapter": "bad/path"})
    assert "_vb_src" not in eng.ctx


def test_oracle_default_prompt_differs(eng, fake_peft, monkeypatch):
    calls = _capture_generate(eng, monkeypatch)
    eng.__dict__.pop("_vb_adapters", None); eng.__dict__.pop("_vb_pm", None)
    eng.call("verbalize", {"ctx": "src", "layer": 1, "n": 1, "reader": "oracle", "adapter": "A"})
    assert calls[0]["ids"] != eng._enc(PROMPT)
    eng.__dict__.pop("_vb_adapters", None); eng.__dict__.pop("_vb_pm", None)


def test_adapters_are_unloaded_after_each_call(eng, fake_peft):
    log, loads = fake_peft
    eng.__dict__.pop("_vb_adapters", None); eng.__dict__.pop("_vb_pm", None)
    for a in ("A", "B", "A"):
        eng.call("verbalize", {"ctx": "src", "layer": 1, "n": 1, "reader": "oracle", "adapter": a})
        assert "_vb_pm" not in eng.__dict__ and "_vb_adapters" not in eng.__dict__  # unloaded after the call
    assert loads == ["A", "B", "A"]
    eng.__dict__.pop("_vb_adapters", None); eng.__dict__.pop("_vb_pm", None)


# ---------------------------------------------------------------------------------------------- round 2 checks
def test_src_layer_other_sites_read_src_layer(eng):
    c = eng.ctx["dst"]
    for site in ("attn", "mlp"):
        for l, sl in ((0, 2), (3, 1)):
            r = eng._resolve_ivs(c, [{"kind": "patch", "src": "src", "site": site, "layer": l, "src_layer": sl}])[0]
            assert r["layer"] == l and torch.equal(r["val"], eng._cached("src", site, sl)[-1:].to(r["val"].device))
    r = eng._resolve_ivs(c, [{"kind": "patch", "src": "src", "site": "head", "head": 1, "layer": 0, "src_layer": 2}])[0]
    assert torch.equal(r["val"], eng._cached("src", "head", 2)[-1:][:, 1].to(r["val"].device))


def test_remapped_source_keeps_its_positions(eng, monkeypatch):
    """A source with remapped RoPE ids: the read is that context's residual, not the plain one's."""
    eng.call("ctx_positions", {"name": "src_shift", "base": "src", "moves": [{"span": "word", "shift": 7}]})
    try:
        calls = _capture_generate(eng, monkeypatch)
        p = len(eng.ctx["src"]["ids"]) - 2
        eng.call("verbalize", {"ctx": "src_shift", "layer": 2, "pos": p, "n": 1})
        ref = eng._cached("src_shift", "resid", 2)[p]
        plain = eng._cached("src", "resid", 2)[p]
        assert not torch.allclose(ref, plain, atol=1e-4)  # the remap does change this residual
        assert torch.allclose(calls[0]["riv"][0]["val"].float().cpu().flatten(), ref, atol=1e-4, rtol=1e-4)
    finally:
        eng.ctx.pop("src_shift", None)
        eng._drop_cache("src_shift")


def test_control_does_not_touch_global_rng(eng):
    torch.manual_seed(123)
    a = torch.rand(3)
    torch.manual_seed(123)
    eng.call("verbalize", {"ctx": "src", "layer": 1, "n": 1, "seed": 5})
    assert torch.equal(torch.rand(3), a)


class _Wrap(torch.nn.Module):
    """What peft's LoRA injection does to a target Linear: the original moves to .base_layer."""

    def __init__(self, base):
        super().__init__()
        self.base_layer = base

    @property
    def weight(self):
        return self.base_layer.weight

    def forward(self, x):
        return self.base_layer(x)


def test_oracle_leaves_parameter_names_and_weight_ops_intact(eng, monkeypatch):
    """Real peft (PeftModel.from_pretrained / load_adapter) injects LoRA layers into self.hf in place, so target params
    are renamed `...q_proj.base_layer.weight`. The spec says the adapter is disabled outside the op; ops that address
    weights by name (weights_edit, weights_reset, ops_edit, lora export) must keep working after an oracle read."""
    swapped = []

    class PeftModel:
        @classmethod
        def from_pretrained(cls, model, path, adapter_name="default"):
            for layer in model.model.layers:
                swapped.append((layer.self_attn, layer.self_attn.q_proj))
                layer.self_attn.q_proj = _Wrap(layer.self_attn.q_proj)
            pm = cls()
            pm.model = model
            pm.base_model = _FakeBase([])
            return pm

        def load_adapter(self, path, adapter_name):
            pass

        def set_adapter(self, name):
            pass

        def unload(self):
            for att, q in swapped:
                att.q_proj = q
            return self.model
    mod = types.ModuleType("peft")
    mod.PeftModel = PeftModel
    monkeypatch.setitem(sys.modules, "peft", mod)
    eng.__dict__.pop("_vb_adapters", None); eng.__dict__.pop("_vb_pm", None)
    names = set(dict(eng.hf.named_parameters()))
    try:
        eng.call("verbalize", {"ctx": "src", "layer": 1, "n": 1, "reader": "oracle", "adapter": "A"})
        assert set(dict(eng.hf.named_parameters())) == names, "oracle read left the model's parameter names changed"
        eng.call("weights_edit", {"param": "model.layers.0.self_attn.q_proj.weight", "op": "scale", "index": [0], "factor": 1.0})
        eng.call("weights_reset", {})
    finally:
        for att, q in swapped:
            att.q_proj = q
        eng.__dict__.pop("_vb_adapters", None); eng.__dict__.pop("_vb_pm", None)


# ---------------------------------------------------------------------------------------------- round 3 checks
def _names(eng):
    return set(dict(eng.hf.named_parameters()))


def test_failed_adapter_load_leaves_model_clean_fake(eng, monkeypatch):
    """Real peft injects LoRA layers before it loads the weights, so a bad adapter (wrong shapes: an adapter for another
    model) raises *after* self.hf was changed. The LabError must leave the model as it was."""
    swapped = []

    class PeftModel:
        @classmethod
        def from_pretrained(cls, model, path, adapter_name="default"):
            for layer in model.model.layers:
                swapped.append((layer.self_attn, layer.self_attn.q_proj))
                layer.self_attn.q_proj = _Wrap(layer.self_attn.q_proj)
            raise RuntimeError("Error(s) in loading state_dict: size mismatch for lora_B")
    mod = types.ModuleType("peft")
    mod.PeftModel = PeftModel
    monkeypatch.setitem(sys.modules, "peft", mod)
    from interpctl.engine import LabError

    eng.__dict__.pop("_vb_adapters", None); eng.__dict__.pop("_vb_pm", None)
    names = _names(eng)
    try:
        with pytest.raises(LabError):
            eng.call("verbalize", {"ctx": "src", "layer": 1, "n": 1, "reader": "oracle", "adapter": "A"})
        assert _names(eng) == names, "a failed adapter load left LoRA wrappers in the model"
    finally:
        for att, q in swapped:
            att.q_proj = q
        eng.__dict__.pop("_vb_adapters", None); eng.__dict__.pop("_vb_pm", None)


def test_error_after_load_before_generation_unloads_fake(eng, fake_peft, monkeypatch):
    """The adapter is loaded before the source residual is resolved; an error there must still unload it."""
    log, loads = fake_peft
    eng.__dict__.pop("_vb_adapters", None); eng.__dict__.pop("_vb_pm", None)

    def boom(c, ivs):
        raise RuntimeError("resolve failed")
    monkeypatch.setattr(eng, "_resolve_ivs", boom)
    try:
        with pytest.raises(RuntimeError):
            eng.call("verbalize", {"ctx": "src", "layer": 1, "n": 1, "reader": "oracle", "adapter": "A"})
        assert "_vb_pm" not in eng.__dict__ and log and log[-1] == "unload", "adapter left loaded after an error"
    finally:
        eng.__dict__.pop("_vb_adapters", None); eng.__dict__.pop("_vb_pm", None)


@pytest.fixture
def lora_dirs(eng, tmp_path):
    peft = pytest.importorskip("peft")
    out = {}
    for tag, init in (("zero", True), ("rand", False)):
        torch.manual_seed(0)
        pm = peft.get_peft_model(eng.hf, peft.LoraConfig(r=2, target_modules=["q_proj", "v_proj"], init_lora_weights=init))
        pm.save_pretrained(str(tmp_path / tag))
        pm.unload()
    return {t: str(tmp_path / t) for t in ("zero", "rand")}


def test_real_peft_zero_adapter_equals_self_and_random_matches_manual(eng, lora_dirs):
    from peft import PeftModel

    names = _names(eng)
    s = eng.call("verbalize", {"ctx": "src", "layer": 1, "n": 5})
    z = eng.call("verbalize", {"ctx": "src", "layer": 1, "n": 5, "reader": "oracle", "adapter": lora_dirs["zero"], "prompt": PROMPT})
    assert z["text"] == s["text"] and z["control_text"] == s["control_text"]
    r = eng.call("verbalize", {"ctx": "src", "layer": 1, "n": 5, "reader": "oracle", "adapter": lora_dirs["rand"], "prompt": PROMPT})
    assert r["text"] != s["text"]
    # independent: source residual from the base model, generation with the adapter on
    dst = {"name": "_m", "ids": eng._enc(PROMPT), "text": PROMPT, "spans": {}, "metric": None}
    riv = eng._resolve_ivs(dst, [{"kind": "patch", "src": "src", "layer": 1, "pos": "decision"}])
    pm = PeftModel.from_pretrained(eng.hf, lora_dirs["rand"])
    try:
        man = eng._generate(dst, riv, 5)
    finally:
        pm.unload()
    assert man == r["text"]
    assert _names(eng) == names and eng.call("verbalize", {"ctx": "src", "layer": 1, "n": 5}) == s


def test_real_peft_shape_mismatch_adapter_leaves_model_clean(eng, lora_dirs, tmp_path):
    import os
    from safetensors.torch import load_file, save_file
    from interpctl.engine import LabError

    bad = tmp_path / "bad"
    bad.mkdir()
    sd = load_file(os.path.join(lora_dirs["rand"], "adapter_model.safetensors"))
    save_file({k: torch.zeros(v.shape[0] + 3, v.shape[1]) if "lora_B" in k else v for k, v in sd.items()},
              str(bad / "adapter_model.safetensors"))
    (bad / "adapter_config.json").write_text(open(os.path.join(lora_dirs["rand"], "adapter_config.json")).read())
    names = _names(eng)
    s = eng.call("verbalize", {"ctx": "src", "layer": 1, "n": 5})
    with pytest.raises(LabError):
        eng.call("verbalize", {"ctx": "src", "layer": 1, "n": 5, "reader": "oracle", "adapter": str(bad), "prompt": PROMPT})
    try:
        assert _names(eng) == names, "failed load left LoRA layers in self.hf"
        assert eng.call("verbalize", {"ctx": "src", "layer": 1, "n": 5}) == s, "failed load changed later reads"
    finally:  # do not poison later tests if the defect is present
        from peft.tuners.lora import LoraLayer
        for parent in list(eng.hf.modules()):
            for cn, ch in list(parent.named_children()):
                if isinstance(ch, LoraLayer):
                    setattr(parent, cn, ch.base_layer)
        eng.__dict__.pop("_vb_adapters", None); eng.__dict__.pop("_vb_pm", None)


def test_real_peft_weight_edit_survives_oracle(eng, lora_dirs):
    p = "model.layers.0.self_attn.q_proj.weight"
    w0 = eng.hf.model.layers[0].self_attn.q_proj.weight.detach().clone()
    eng.call("weights_edit", {"param": p, "op": "scale", "index": [0], "factor": 2.0})
    w1 = eng.hf.model.layers[0].self_attn.q_proj.weight.detach().clone()
    eng.call("verbalize", {"ctx": "src", "layer": 1, "n": 2, "reader": "oracle", "adapter": lora_dirs["rand"], "prompt": PROMPT})
    assert torch.equal(eng.hf.model.layers[0].self_attn.q_proj.weight, w1) and not torch.equal(w0, w1)
    eng.call("weights_reset", {})
    assert torch.equal(eng.hf.model.layers[0].self_attn.q_proj.weight, w0)
