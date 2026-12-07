"""edit_from_model and diff_run on the random tiny Qwen3 (CPU): a fake fine-tune (full checkpoint and PEFT adapter) is loaded
as an edit session exactly, params= / scale= apply part of it, rollback is bit-exact, strict refuses foreign tensors, and
diff_run localizes the change (layers below the edited one are untouched) and saves diff directions."""

import json

import pytest
import torch
from safetensors.torch import save_file

from interpctl.ops_edit import _sha
from interpctl.ops_lora import lora_config
from interpctl._util import MOCK_MODEL

D2 = "model.layers.2.mlp.down_proj.weight"
N2 = "model.layers.2.post_attention_layernorm.weight"


@pytest.fixture(scope="module")
def eng(tmp_path_factory):
    pytest.importorskip("transformers")
    from interpctl.engine import Engine

    try:
        e = Engine(MOCK_MODEL, device="cpu", workdir=str(tmp_path_factory.mktemp("lab_diff")))
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")
    e.op_ctx_add("a", text="The river begins high in the mountains and winds slowly to the sea.")
    e.op_ctx_add("b", text="In 1905 the town built a small stone library.")
    return e


@pytest.fixture(autouse=True)
def clean(eng):
    yield
    if eng._edit is not None:
        eng.op_edit_rollback(eng._edit["name"])


def fake_ft(eng, tmp_path, extra=None):
    """A 'fine-tune' that changes layer 2's down_proj and post-attention norm; returns (dir, expected tensors)."""
    g = torch.Generator().manual_seed(0)
    sd = {k: v.detach().clone() for k, v in eng.hf.state_dict().items()}
    sd[D2] = sd[D2] + 0.05 * torch.randn(sd[D2].shape, generator=g)
    sd[N2] = sd[N2] * 1.5
    sd.update(extra or {})
    d = tmp_path / "ft"
    d.mkdir()
    keys = sorted(sd)
    save_file({k: sd[k].contiguous() for k in keys[: len(keys) // 2]}, str(d / "model-00001-of-00002.safetensors"))  # sharded
    save_file({k: sd[k].contiguous() for k in keys[len(keys) // 2:]}, str(d / "model-00002-of-00002.safetensors"))
    return d, sd


def test_checkpoint_roundtrip(eng, tmp_path):
    d, sd = fake_ft(eng, tmp_path)
    base = {k: _sha(v) for k, v in eng._params().items()}
    r = eng.op_edit_from_model(str(d), name="ft")
    assert r["source"] == "checkpoint" and r["n_changed_params"] == 2 and r["max_abs_err"] == 0.0
    assert {p for p, _, _ in r["top_params"]} == {D2, N2}
    assert [row[0] for row in r["per_layer"]] == [2] and r["per_layer"][0][1] > 0
    assert set(r["per_module"]) == {"down_proj", "post_attention_layernorm"}
    P = eng._params()
    for p in (D2, N2):
        assert torch.equal(P[p], sd[p])
    assert json.loads(open(r["table"]).read())[0]["param"] in (D2, N2)
    st = eng.op_edit_status("ft")
    assert {e["kind"] for e in st["edits"]} == {"from_model"} and sorted(st["weights_differ_from_base"]) == sorted([D2, N2])
    st = eng.op_edit_status("ft", limit=1)
    assert (st["n_edits"], st["n_touched"], st["n_differ"]) == (2, 2, 2) and len(st["edits"]) == len(st["touched"]) == 1
    out = eng.op_edit_rollback("ft")
    assert out["bit_exact_base"] and {k: _sha(v) for k, v in eng._params().items()} == base


def test_max_abs_err_is_against_the_target(eng, tmp_path):
    """An entry of order 1 that becomes tiny: fl(t - b) = -b, so W_base + diff misses W_ft by |t| (seen on Qwen3-1.7B's
    embed_tokens at 2^-30); max_abs_err must report it instead of comparing the realised change with the rounded diff."""
    b = float(eng._params()[D2][0, 0])
    t = b * 2.0 ** -30
    D = {D2: eng._params()[D2].detach().clone()}
    D[D2][0, 0] = t
    d, _ = fake_ft(eng, tmp_path, extra=D)
    r = eng.op_edit_from_model(str(d), name="ft")
    assert float(eng._params()[D2][0, 0]) == 0.0  # the fp32 limitation itself
    assert r["max_abs_err"] == pytest.approx(abs(t), rel=1e-6) and r["n_inexact"] == 1


def test_params_scale_and_noop(eng, tmp_path):
    d, sd = fake_ft(eng, tmp_path)
    B = eng._params()[D2].detach().clone()
    r = eng.op_edit_from_model(str(d), name="half", params=["*mlp*"], scale=0.5)
    assert r["n_changed_params"] == 1 and r["top_params"][0][0] == D2
    assert torch.allclose(eng._params()[D2], B + 0.5 * (sd[D2] - B), atol=1e-7)
    eng.op_edit_rollback("half")
    r = eng.op_edit_from_model(str(d), name="zero", scale=0.0)  # the no-op control
    assert r["n_changed_params"] == 0 and eng.op_diff_run("a")["kl"]["max"] == 0.0


def test_strict_and_shapes(eng, tmp_path):
    from interpctl.engine import LabError

    d, _ = fake_ft(eng, tmp_path, extra={"model.layers.9.mlp.down_proj.weight": torch.zeros(3, 3)})
    with pytest.raises(LabError, match="no parameter in the base"):
        eng.op_edit_from_model(str(d))
    r = eng.op_edit_from_model(str(d), name="loose", strict=False)
    assert r["n_changed_params"] == 2 and "skipped" in r["warnings"][0]
    eng.op_edit_rollback("loose")
    d2 = tmp_path / "bad"
    d2.mkdir()
    save_file({D2: torch.zeros(5, 5)}, str(d2 / "model.safetensors"))
    with pytest.raises(LabError, match="shape mismatch"):
        eng.op_edit_from_model(str(d2))


def test_lora_adapter(eng, tmp_path):
    g = torch.Generator().manual_seed(1)
    W = eng._params()[D2]
    A, Bm = torch.randn(4, W.shape[1], generator=g), torch.randn(W.shape[0], 4, generator=g) * 0.01
    d = tmp_path / "adapter"
    d.mkdir()
    save_file({"base_model.model.model.layers.2.mlp.down_proj.lora_A.weight": A,
               "base_model.model.model.layers.2.mlp.down_proj.lora_B.weight": Bm}, str(d / "adapter_model.safetensors"))
    cfg = lora_config(MOCK_MODEL, 4, ["down_proj"])
    cfg["lora_alpha"] = 8  # scale alpha / r = 2
    (d / "adapter_config.json").write_text(json.dumps(cfg))
    want = W.detach().float() + 2 * Bm @ A
    r = eng.op_edit_from_model(str(d), name="lora")
    assert r["source"] == "lora" and r["n_changed_params"] == 1
    assert torch.allclose(eng._params()[D2].float(), want, atol=1e-6)


def test_diff_run_localizes(eng, tmp_path):
    d, _ = fake_ft(eng, tmp_path)
    eng.op_edit_from_model(str(d), name="ft")
    r = eng.op_diff_run(["a", "b"], save_dirs="ft")
    rel = {l: x for l, x, _ in r["per_layer"]}
    assert rel[0] == rel[1] == 0.0 and rel[2] > 0 and rel[3] > 0
    assert r["kl"]["max"] > 0 and r["n_positions"] == sum(len(eng.ctx[n]["ids"]) for n in "ab")
    assert len(r["tokens"]["promoted"]) == 15 and set(r["dirs"]["vocab"]) <= {f"ft:L{l}" for l in (2, 3)}
    assert eng.dirs["ft:L1"]["norm"] == 0.0 and eng.dirs["ft:L2"]["norm"] > 0
    assert eng.op_dir_vocab("ft:L3")["top"]
    # the session's weights are back in place after the base pass, and a second call gives the same numbers
    assert eng.op_edit_status("ft")["weights_differ_from_base"]
    assert eng.op_diff_run(["a", "b"])["kl"]["mean"] == pytest.approx(r["kl"]["mean"], abs=1e-6)
    one = eng.op_diff_run("a", pos="decision", layers=[2])
    assert one["n_positions"] == 1 and [l for l, _, _ in one["per_layer"]] == [2]
    assert one["per_ctx"][0]["top_next_base"] != one["per_ctx"][0]["top_next_edited"] or one["kl"]["max"] < 1e-3


def test_diff_run_needs_session(eng):
    from interpctl.engine import LabError

    with pytest.raises(LabError, match="no active edit session"):
        eng.op_diff_run("a")


def test_export_import_with_norms(eng, tmp_path):
    """1-D diffs (norm gains) survive edit_export / edit_import."""
    d, sd = fake_ft(eng, tmp_path)
    eng.op_edit_from_model(str(d), name="ft")
    eng.op_edit_export("ft", str(tmp_path / "exp"))
    eng.op_edit_rollback("ft")
    r = eng.op_edit_import(str(tmp_path / "exp"))
    assert torch.equal(eng._params()[N2], sd[N2]) and r.get("reproduced", True)


def test_call_json(eng, tmp_path):
    d, _ = fake_ft(eng, tmp_path)
    eng.call("edit_from_model", {"src": str(d), "name": "ft"})
    json.dumps(eng.call("diff_run", {"ctxs": ["a"], "save_dirs": "x"}))
