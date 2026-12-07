"""verbalize (Patchscopes / activation oracle) on the random tiny Qwen3 (CPU): the src_layer hook, the read, its control."""
import pytest

from interpctl._util import MOCK_MODEL


@pytest.fixture(scope="module")
def eng(tmp_path_factory):
    pytest.importorskip("transformers")
    from interpctl.engine import Engine

    try:
        e = Engine(MOCK_MODEL, device="cpu", workdir=str(tmp_path_factory.mktemp("lab")))
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")
    e.call("ctx_add", {"name": "src", "text": "The capital of France is Paris and the river is the Seine."})
    e.call("ctx_add", {"name": "dst", "text": "cat -> cat; 1135 -> 1135; hello -> hello; ?"})
    return e


def _top(eng, ivs):
    return eng.call("run", {"ctx": "dst", "ivs": ivs, "topk": 5})["top_next"]


def test_patch_src_layer_default_and_effect(eng):
    base = _top(eng, [])
    same = [{"kind": "patch", "src": "src", "layer": 2, "pos": "decision"}]
    explicit = [dict(same[0], src_layer=2)]
    other = [dict(same[0], src_layer=0)]
    assert _top(eng, same) == _top(eng, explicit)  # default src_layer = layer
    assert _top(eng, other) != _top(eng, same)  # reading another layer changes the written value
    assert _top(eng, same) != base


def test_verbalize_matches_manual_patch_and_cleans_up(eng):
    n_ctx = set(eng.ctx)
    r = eng.call("verbalize", {"ctx": "src", "layer": 1, "pos": 3, "target_layer": 2, "n": 5})
    assert set(eng.ctx) == n_ctx and not [k for k in eng.cache if k[0] == "_vb_src"]
    assert r["reader"] == "self" and r["src"] == ["src", 1, 3] and r["target_layer"] == 2
    assert isinstance(r["text"], str) and isinstance(r["control_text"], str)
    # same read by hand: source residual at (layer 1, pos 3) written into the last prompt token at layer 2
    eng.call("ctx_add", {"name": "cut", "text": "x"})
    eng.ctx["cut"]["ids"] = list(eng.ctx["src"]["ids"][:4])
    riv = eng._resolve_ivs(eng.ctx["dst"], [{"kind": "patch", "src": "cut", "layer": 2, "src_layer": 1, "pos": "decision"}])
    assert eng._generate(eng.ctx["dst"], riv, 5) == r["text"]


def test_verbalize_control_is_seeded_and_default_target(eng):
    a = eng.call("verbalize", {"ctx": "src", "layer": 2, "pos": "decision", "n": 6, "seed": 1})
    b = eng.call("verbalize", {"ctx": "src", "layer": 2, "pos": "decision", "n": 6, "seed": 1})
    assert a == b and a["target_layer"] == 2
    texts = {eng.call("verbalize", {"ctx": "src", "layer": 2, "n": 6, "seed": s})["control_text"] for s in range(6)}
    assert len(texts) > 1  # the control really is random, varying with the seed
    custom = eng.call("verbalize", {"ctx": "src", "layer": 2, "prompt": "Tell me about: ?", "n": 3})
    assert isinstance(custom["text"], str)


def test_verbalize_real_vs_random_source_differ_somewhere(eng):
    reads = {(l, p): eng.call("verbalize", {"ctx": "src", "layer": l, "pos": p, "n": 4}) for l in (1, 3) for p in (0, 5, -1)}
    assert any(r["text"] != r["control_text"] for r in reads.values())
    assert len({r["text"] for r in reads.values()}) > 1  # different sources give different reads


def test_verbalize_errors(eng):
    from interpctl.engine import LabError

    for bad in ({"layer": 99}, {"layer": 1, "target_layer": -1}, {"layer": 1, "reader": "x"}, {"layer": 1, "reader": "oracle"},
                {"layer": 1, "adapter": "foo"}, {"layer": 1, "pos": "all"}, {"layer": 1, "prompt": ""}):
        with pytest.raises(LabError):
            eng.call("verbalize", {"ctx": "src", **bad})
    with pytest.raises(LabError):
        eng.call("verbalize", {"ctx": "nope", "layer": 1})


def test_oracle_adapter_load_failure_is_laberror(eng, tmp_path):
    from interpctl.engine import LabError

    with pytest.raises(LabError):  # either peft is missing or the path is not an adapter
        eng.call("verbalize", {"ctx": "src", "layer": 1, "reader": "oracle", "adapter": str(tmp_path / "none")})


def test_oracle_zero_adapter_equals_self_and_is_disabled_after(eng, tmp_path):
    pytest.importorskip("peft")
    import torch
    from peft import LoraConfig, get_peft_model

    base_sd = {k: v.clone() for k, v in eng.hf.state_dict().items()}
    pm = get_peft_model(eng.hf, LoraConfig(r=2, target_modules=["q_proj", "v_proj"]))  # B=0: a no-op adapter
    pm.save_pretrained(str(tmp_path))
    pm.unload()
    assert set(eng.hf.state_dict()) == set(base_sd)
    s = eng.call("verbalize", {"ctx": "src", "layer": 1, "n": 5})
    o = eng.call("verbalize", {"ctx": "src", "layer": 1, "n": 5, "reader": "oracle", "adapter": str(tmp_path),
                                  "prompt": "cat -> cat; 1135 -> 1135; hello -> hello; ?"})
    assert o["reader"] == "oracle" and o["text"] == s["text"]
    after = eng.call("verbalize", {"ctx": "src", "layer": 1, "n": 5})
    assert after["text"] == s["text"]
    assert not any(getattr(m, "disable_adapters", True) is False for m in eng.hf.modules() if hasattr(m, "disable_adapters"))
