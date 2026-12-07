"""edit_export_lora on the random tiny Qwen3 (CPU): factor conversion (exact rank-1, truncated SVD with a declared tolerance),
region embedding, the round trip through lora_merge (peft loads and merges the written adapter) for every edit kind, refusals, the src= form,
a bf16 session and the JSON result through Engine.call."""

import json
import re

import pytest
import torch
from safetensors.torch import load_file

from interpctl.ops_lora import KEY_RE, lora_embed, lora_factors, lora_merge, lora_pad, lora_state_dict
from interpctl._util import MOCK_MODEL

O2 = "model.layers.2.self_attn.o_proj.weight"
MERGE_KEY = re.compile(r"base_model\.model\.(.+)\.lora_[AB](?:\.default)?\.weight")  # adapter key -> base weight name, as a LoRA merge maps them


def _make(tmp, dtype=None):
    pytest.importorskip("transformers")
    pytest.importorskip("peft")  # the adapter config is written and the round trip checked by peft
    from interpctl.engine import Engine

    try:
        return Engine(MOCK_MODEL, device="cpu", dtype=dtype, workdir=str(tmp))
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")


@pytest.fixture(scope="module")
def eng(tmp_path_factory):
    return _make(tmp_path_factory.mktemp("lab_lora"))


@pytest.fixture(autouse=True)
def clean(eng):
    yield
    if eng._edit is not None:
        eng.op_edit_rollback(eng._edit["name"])
    eng.op_weights_reset()


def session(eng, name="t"):
    """project_out (rank-1), rank1, scale (dense, rank 2) and set_from (dense, rank <= 16)."""
    eng.op_dir_save("rnd", torch.randn(eng.d, generator=torch.Generator().manual_seed(3)).tolist())
    eng.op_edit_begin(name)
    eng.op_edit_apply(name, "project_out", O2, head=1, dir="rnd", side="out")
    eng.op_edit_apply(name, "rank1", "q_proj", layer=0, head=2, u="random", v="random", norm=0.3, seed=1)
    eng.op_edit_apply(name, "scale", "down_proj", layer=1, rows=[3, 5], factor=0.5)
    eng.op_edit_apply(name, "set_from", "o_proj", layer=3, head=0, src_param="o_proj", src_layer=2, src_head=1)


def merge_err(eng, d):
    s = eng._edit
    merged = lora_merge(d, s["base"])
    P = eng._params()
    assert set(merged) == set(s["base"])
    return max(float((merged[p] - P[p].float()).abs().max()) for p in merged)


# ------------------------------------------------------------------ pure functions
def test_factors_rank2_dense():
    g = torch.Generator().manual_seed(0)
    D = torch.randn(9, 2, generator=g) @ torch.randn(2, 12, generator=g)
    A, B, rel, k_tol = lora_factors({"delta": D}, 5, 1e-6)
    assert A.shape == (2, 12) and B.shape == (9, 2) and k_tol == 2 and rel == 0.0
    assert float((B @ A - D).abs().max()) < 1e-5


def test_factors_truncation_and_k_tol():
    D = torch.randn(10, 12, generator=torch.Generator().manual_seed(1))
    A, B, rel, k_tol = lora_factors({"delta": D}, 3, 1e-3)
    S = torch.linalg.svdvals(D)
    want = float((S[3:] ** 2).sum().sqrt() / (S ** 2).sum().sqrt())
    assert A.shape[0] == 3 and rel == pytest.approx(want, rel=1e-4)
    assert float((D - B @ A).norm() / D.norm()) == pytest.approx(want, rel=1e-4)
    assert k_tol == 10  # a full-rank random block only meets tol 1e-3 with (nearly) all singular values
    _, _, _, k5 = lora_factors({"delta": D}, 3, 0.5)
    tails = [(float((S[k:] ** 2).sum().sqrt() / (S ** 2).sum().sqrt())) for k in range(11)]
    assert k5 == next(k for k in range(1, 11) if tails[k] <= 0.5)


def test_factors_rank1_exact_and_zero():
    u, v = torch.randn(6), torch.randn(5)
    A, B, rel, k = lora_factors({"alpha": -1.0, "u": u, "v": v}, 4, 1e-9)
    assert rel == 0.0 and k == 1 and torch.equal(B[:, 0], -u) and torch.equal(A[0], v)
    A, B, rel, k = lora_factors({"delta": torch.zeros(4, 3)}, 4, 1e-9)
    assert float(B.abs().max()) == 0 and A.shape == (1, 3) and k == 1


@pytest.mark.parametrize("rows,cols", [([1, 4, 6], {"start": 2, "end": 5}), (None, [0, 7]), ({"start": 3, "end": 7}, None)])
def test_embed_reproduces_embedded_delta(rows, cols):
    out, inp = 8, 9
    nr = 8 if rows is None else (len(rows) if isinstance(rows, list) else rows["end"] - rows["start"])
    nc = 9 if cols is None else (len(cols) if isinstance(cols, list) else cols["end"] - cols["start"])
    A, B = torch.randn(2, nc), torch.randn(nr, 2)
    Af, Bf = lora_embed(A, B, rows, cols, out, inp)
    ref = torch.zeros(out, inp)
    from interpctl.ops_edit import _ix
    ref[_ix(rows, cols, "cpu")] = B @ A
    assert Af.shape == (2, inp) and Bf.shape == (out, 2) and torch.allclose(Bf @ Af, ref, atol=1e-6)


def test_pad_adds_zeros_only():
    A, B = torch.randn(2, 5), torch.randn(4, 2)
    Ap, Bp = lora_pad(A, B, 5)
    assert Ap.shape == (5, 5) and Bp.shape == (4, 5) and torch.equal(Ap[:2], A) and torch.equal(Bp[:, :2], B)
    assert float(Ap[2:].abs().max()) == 0 and float(Bp[:, 2:].abs().max()) == 0
    with pytest.raises(ValueError):
        lora_pad(A, B, 1)


def test_state_dict_keys():
    p, q = "model.layers.0.self_attn.q_proj.weight", "model.layers.1.self_attn.q_proj.weight"
    sd = lora_state_dict({p: (torch.ones(1, 4), torch.ones(3, 1))}, 2, [q], {q: [3, 4]})
    assert sorted(sd) == sorted(f"base_model.model.{m}.lora_{x}.weight" for m in (p[:-7], q[:-7]) for x in "AB")
    assert sd[f"base_model.model.{q[:-7]}.lora_A.weight"].shape == (2, 4) and sd[f"base_model.model.{p[:-7]}.lora_B.weight"].shape == (3, 2)


# ------------------------------------------------------------------ round trip (required)
@pytest.mark.parametrize("pad", [True, False])
def test_round_trip(eng, tmp_path, pad):
    session(eng)
    res = eng.op_edit_export_lora(str(tmp_path / "a"), rank=16, tol=1e-6, pad_untouched=pad)
    d = tmp_path / "a"
    assert merge_err(eng, str(d)) < 1e-5
    assert res["verify"]["reproduced"] and res["verify"]["max_abs_err"] < 1e-5 and res["verify"]["against"] == "current weights"
    cfg = json.loads((d / "adapter_config.json").read_text())
    assert cfg["r"] == cfg["lora_alpha"] == res["r"] and cfg["peft_type"] == "LORA" and not cfg["use_rslora"]
    assert cfg["target_modules"] == ["down_proj", "o_proj", "q_proj"] == res["target_modules"]
    sd = load_file(str(d / "adapter_model.safetensors"))
    r = cfg["r"]
    assert r == 16  # set_from on a head's [64, 16] block; the other parameters need 1 and 2
    assert res["n_keys"] == len(sd)
    for k, t in sd.items():
        m = MERGE_KEY.fullmatch(k)
        assert m and KEY_RE.fullmatch(k) and m.group(1) + ".weight" in eng._params()
        assert t.is_contiguous() and t.dtype == torch.float32
        assert t.shape == ((r, eng._params()[m.group(1) + ".weight"].shape[1]) if ".lora_A." in k else (eng._params()[m.group(1) + ".weight"].shape[0], r))
    touched = set(eng._edit["base"])
    zero_mods = {MERGE_KEY.fullmatch(k).group(1) + ".weight" for k, t in sd.items() if float(t.abs().max()) == 0}
    assert not (zero_mods & touched)
    if pad:
        assert zero_mods and len(sd) == 2 * 4 * 3  # every layer x {q, o, down}
    else:
        assert not zero_mods and len(sd) == 2 * len(touched)
    man = json.loads((d / "lab_lora_manifest.json").read_text())
    assert man["format"] == "interpctl-lora/1" and man["pad_untouched"] is pad and man["lora_alpha"] == man["r"]
    assert set(man["base_sha256"]) == touched and set(man["files"]) == {"adapter_config.json", "adapter_model.safetensors"}
    assert man["modules"]["model.layers.3.self_attn.o_proj"]["n_dense"] == 1
    assert man["modules"]["model.layers.2.self_attn.o_proj"]["n_rank1"] == 1


def test_rank_is_max_over_parameters(eng, tmp_path):
    session(eng)
    res = eng.op_edit_export_lora(str(tmp_path / "a"), rank=16, tol=1e-6)
    ks = {p: m["rank"] for p, m in res["modules"].items()}
    assert res["r"] == max(ks.values()) and ks["model.layers.2.self_attn.o_proj"] == 1 and ks["model.layers.1.mlp.down_proj"] == 2
    assert res["vllm_flags"] == "--enable-lora --max-lora-rank 16"
    assert res["max_rel_err"] <= 1e-6 and res["warnings"] == []


def test_two_edits_same_parameter_concatenate(eng, tmp_path):
    eng.op_edit_begin("t")
    eng.op_edit_apply("t", "rank1", O2, u="random", v="random", norm=0.5, seed=1)
    eng.op_edit_apply("t", "rank1", O2, head=1, u="random", v="random", norm=0.5, seed=2)  # overlapping regions
    eng.op_edit_apply("t", "scale", O2, head=0, factor=0.25)
    res = eng.op_edit_export_lora(str(tmp_path / "a"), rank=16, tol=1e-6, pad_untouched=False)
    assert res["modules"]["model.layers.2.self_attn.o_proj"]["rank"] == 2 + 16 and res["r"] == 18
    assert res["verify"]["reproduced"] and merge_err(eng, str(tmp_path / "a")) < 1e-5
    assert res["vllm_flags"] == "--enable-lora --max-lora-rank 32"


def test_cancelling_edits_verify_finite(eng, tmp_path):
    """Edits whose net change is exactly zero: verify judges the absolute error, max_rel_err stays finite, JSON is strict."""
    eng.op_edit_begin("t")
    eng.op_edit_apply("t", "scale", O2, layer=1, head=0, factor=2.0)
    eng.op_edit_apply("t", "scale", O2, layer=1, head=0, factor=0.5)
    res = eng.op_edit_export_lora(str(tmp_path / "a"), rank=4, tol=0.9)
    v = res["verify"]
    assert v["reproduced"] is True and v["max_abs_err"] < 1e-5 and v["max_rel_err"] == 0.0 and v["zero_change_params"]
    assert any("exactly zero" in w for w in res["warnings"])
    json.loads(json.dumps(res, allow_nan=False))
    json.loads((tmp_path / "a" / "lab_lora_manifest.json").read_text())


# ------------------------------------------------------------------ refusals
def test_dense_needs_rank(eng, tmp_path):
    from interpctl.engine import LabError

    eng.op_edit_begin("t")
    # planted rank-4 dense diff: scale of 4 rows of a random matrix
    eng.op_edit_apply("t", "scale", "down_proj", layer=1, rows=[0, 1, 2, 3], factor=0.5)
    with pytest.raises(LabError, match="needs rank 4"):
        eng.op_edit_export_lora(str(tmp_path / "a"), rank=2, tol=1e-6)
    assert not (tmp_path / "a" / "adapter_config.json").exists()
    res = eng.op_edit_export_lora(str(tmp_path / "a"), rank=4, tol=1e-6)
    assert res["r"] == 4 and res["verify"]["reproduced"]
    # loosening tol accepts the truncation and reports its size
    res = eng.op_edit_export_lora(str(tmp_path / "b"), rank=2, tol=0.9)
    assert 0 < res["max_rel_err"] <= 0.9 and res["r"] == 2


@pytest.mark.parametrize("param", ["model.embed_tokens.weight", "model.layers.1.input_layernorm.weight",
                                   "model.layers.1.self_attn.q_norm.weight", "model.norm.weight"])
def test_non_projection_refused(eng, tmp_path, param):
    from interpctl.engine import LabError

    eng.op_edit_begin("t")
    n = eng._params()[param].shape
    kw = {"u": "random", "v": "random"} if len(n) == 2 else {}
    if len(n) == 2:
        eng.op_edit_apply("t", "rank1", param, norm=0.1, **kw)
    else:  # 1-d parameters cannot take rank-1 edits; fake the diff record
        eng._touch(eng._edit, param)
        eng._edit["edits"].append({"id": 0, "kind": "scale", "param": param, "shape": list(n), "rows": None, "cols": None,
                                   "delta": torch.zeros(1, n[0])})
    with pytest.raises(LabError, match="projection matrices only"):
        eng.op_edit_export_lora(str(tmp_path / "a"))


def test_existing_dir_no_session_no_edits_bad_dtype(eng, tmp_path):
    from interpctl.engine import LabError

    with pytest.raises(LabError, match="no edit session"):
        eng.op_edit_export_lora(str(tmp_path / "a"))
    eng.op_edit_begin("t")
    with pytest.raises(LabError, match="no edits"):
        eng.op_edit_export_lora(str(tmp_path / "a"))
    eng.op_edit_apply("t", "scale", O2, head=0, factor=0.5)
    with pytest.raises(LabError, match="dtype"):
        eng.op_edit_export_lora(str(tmp_path / "a"), dtype="int8")
    eng.op_edit_export_lora(str(tmp_path / "a"), rank=16)
    with pytest.raises(LabError, match="overwrite"):
        eng.op_edit_export_lora(str(tmp_path / "a"), rank=16)
    assert eng.op_edit_export_lora(str(tmp_path / "a"), rank=16, overwrite=True)["verify"]["reproduced"]
    with pytest.raises(LabError, match="not 'x'"):
        eng.op_edit_export_lora(str(tmp_path / "b"), name="x")


# ------------------------------------------------------------------ src= form
def test_src_form_byte_identical(eng, tmp_path):
    session(eng)
    eng.op_edit_export_lora(str(tmp_path / "from_session"), rank=16, tol=1e-6)
    eng.op_edit_export("t", str(tmp_path / "edits"))
    eng.op_edit_rollback("t")
    res = eng.op_edit_export_lora(str(tmp_path / "from_src"), src=str(tmp_path / "edits"), rank=16, tol=1e-6)
    a, b = load_file(str(tmp_path / "from_session" / "adapter_model.safetensors")), load_file(str(tmp_path / "from_src" / "adapter_model.safetensors"))
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    assert (tmp_path / "from_session" / "adapter_model.safetensors").read_bytes() == (tmp_path / "from_src" / "adapter_model.safetensors").read_bytes()
    assert res["verify"]["reproduced"] and res["verify"]["against"] == "base + sum of diffs" and res["verify"]["max_abs_err"] < 1e-5
    man = json.loads((tmp_path / "from_src" / "lab_lora_manifest.json").read_text())
    assert man["source"]["edit_dir"] and man["source"]["model"] == MOCK_MODEL and man["base_sha256"]


def test_src_form_verify_skipped_when_weights_not_base(eng, tmp_path):
    session(eng)
    eng.op_edit_export("t", str(tmp_path / "edits"))  # session still active: current weights are edited
    res = eng.op_edit_export_lora(str(tmp_path / "a"), src=str(tmp_path / "edits"), rank=16, tol=1e-6)
    assert res["verify"] is None and any("verify skipped" in w for w in res["warnings"])


# ------------------------------------------------------------------ bf16
def test_bf16_session(tmp_path):
    e = _make(tmp_path / "bf", dtype="bfloat16")
    e.op_dir_save("rnd", torch.randn(e.d, generator=torch.Generator().manual_seed(3)).tolist())
    e.op_edit_begin("t")
    e.op_edit_apply("t", "project_out", O2, head=1, dir="rnd", side="out")
    e.op_edit_apply("t", "scale", "down_proj", layer=1, rows=[3, 5], factor=0.5)
    e.op_edit_apply("t", "set_from", "o_proj", layer=3, head=0, src_param="o_proj", src_layer=2, src_head=1)
    res = e.op_edit_export_lora(str(tmp_path / "a"), rank=16, tol=1e-6)
    assert res["verify"]["reproduced"] and res["verify"]["against"] == "base + sum of diffs"
    s = e._edit
    merged = lora_merge(str(tmp_path / "a"), s["base"])
    for p, W in merged.items():
        T = s["base"][p].float().clone()
        for x in s["edits"]:
            if x["param"] == p:
                from interpctl.ops_edit import _delta, _ix
                T[_ix(x["rows"], x["cols"], "cpu")] += _delta(x)
        assert float((W - T).abs().max()) < 1e-6
    # a bf16 adapter file rounds the factors; verify still reports honestly and warns
    res = e.op_edit_export_lora(str(tmp_path / "b"), rank=16, tol=1e-6, dtype="bfloat16")
    assert load_file(str(tmp_path / "b" / "adapter_model.safetensors"))[next(iter(load_file(str(tmp_path / "b" / "adapter_model.safetensors"))))].dtype == torch.bfloat16
    assert res["warnings"] and 0 < res["verify"]["max_rel_err"] < 0.1


# ------------------------------------------------------------------ through Engine.call
def test_call_json(eng, tmp_path):
    session(eng)
    res = eng.call("edit_export_lora", {"path": str(tmp_path / "a"), "rank": 16, "tol": 1e-6})
    json.dumps(res)
    assert res["verify"]["reproduced"] is True and res["lora_alpha"] == res["r"]
    assert res["n_keys"] == 2 * 4  # default pad_untouched=False: only the four touched parameters
    assert "edit_export_lora" in eng.ops_help() and "--max-lora-rank" in eng.ops_help()["edit_export_lora"]


# ------------------------------------------------------------------ PEFT accepts the files (only where peft is installed)
@pytest.mark.parametrize("pad", [True, False])
def test_peft_loads_adapter(tmp_path, pad):
    peft = pytest.importorskip("peft")
    e = _make(tmp_path / "w")
    session(e)
    ids = torch.tensor([e._enc("The river begins high in the mountains and winds slowly.")])
    edited = e.hf(input_ids=ids).logits.detach().clone()
    e.op_edit_export_lora(str(tmp_path / "a"), rank=16, tol=1e-6, pad_untouched=pad)
    e.op_edit_rollback("t")
    base = e.hf(input_ids=ids).logits.detach().clone()
    pm = peft.PeftModel.from_pretrained(e.hf, str(tmp_path / "a"))
    got = pm(input_ids=ids).logits.detach()
    assert float((got - edited).abs().max()) < 1e-3 < float((edited - base).abs().max())
    pm.unload()


# ------------------------------------------------------------------ the merge is peft's (PeftModel.from_pretrained + merge_and_unload)
@pytest.mark.parametrize("pad", [True, False])
def test_lora_merge_by_peft_equals_the_formula(eng, tmp_path, pad):
    """lora_merge (peft loads the written adapter and merges it) equals base + (lora_alpha / r) B A computed by hand from the file's tensors,
    and zero pairs of modules outside `base` (pad_untouched) are skipped while a non-zero pair outside `base` is an error."""
    pytest.importorskip("peft")
    session(eng)
    eng.op_edit_export_lora(str(tmp_path / "a"), rank=16, tol=1e-6, pad_untouched=pad)
    base = eng._edit["base"]
    sd = load_file(str(tmp_path / "a" / "adapter_model.safetensors"))
    cfg = json.loads((tmp_path / "a" / "adapter_config.json").read_text())
    merged = lora_merge(str(tmp_path / "a"), base)
    assert set(merged) == set(base)
    for p, w in merged.items():
        m = p[:-len(".weight")]
        A, B = sd[f"base_model.model.{m}.lora_A.weight"], sd[f"base_model.model.{m}.lora_B.weight"]
        want = base[p].float() + (cfg["lora_alpha"] / cfg["r"]) * (B.float() @ A.float())
        assert float((w - want).abs().max()) <= 1e-6 * max(1.0, float(want.abs().max()))
    some = next(iter(base))
    with pytest.raises(ValueError, match="not in `base`"):
        lora_merge(str(tmp_path / "a"), {k: v for k, v in base.items() if k != some})
