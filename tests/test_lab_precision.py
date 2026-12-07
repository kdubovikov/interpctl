"""Default dtype by fit (precision.py) and the noise floor of bf16 / fp16 results (noise.py), on the random tiny models (CPU).

Device memory and the accelerator are faked: `choose_dtype` is called with device="cuda" / "mps" and the parameter count and free
memory monkeypatched; Engine-level tests run on CPU with `precision.choose_dtype` redirected to a fake accelerator."""

import json

import numpy as np
import pytest
import torch

from interpctl import precision
from interpctl._util import MOCK_MODEL
from ._ctx import two_by_two

GB = 1e9


def _engine(tmp, dtype=None, model=MOCK_MODEL):
    pytest.importorskip("transformers")
    from interpctl.engine import Engine

    try:
        return Engine(model, device="cpu", dtype=dtype, workdir=str(tmp))
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")


# ----------------------------------------------------------------------------- Task 1: dtype by fit
def _fake(monkeypatch, n_params, free):
    monkeypatch.setattr(precision, "count_params", lambda model: (n_params, "test"))
    monkeypatch.setattr(precision, "free_memory", lambda device: (free, "test"))


def test_fits_in_fp32_picks_float32(monkeypatch):
    _fake(monkeypatch, int(1.7e9), 40 * GB)  # 1.2 * 4 * 1.7e9 + 2 GiB = 10.3 GB
    for dev in ("cuda", "mps", "cuda:1"):
        r = precision.choose_dtype("m", dev, None)
        assert r["dtype"] == "float32" and r["chosen"] == "auto" and "warning" not in r
        assert "fp32 needs ~10.3 GB" in r["reason"] and "40.0 GB free" in r["reason"]


def test_does_not_fit_falls_back_to_bf16_with_reason_and_warning(monkeypatch):
    _fake(monkeypatch, int(7.6e9), 22 * GB)  # 1.2 * 4 * 7.6e9 + 2 GiB = 38.6 GB
    r = precision.choose_dtype("m", "cuda", None)
    assert r["dtype"] == "bfloat16" and r["chosen"] == "auto"
    assert "fp32 needs ~38.6 GB" in r["reason"] and "22.0 GB free" in r["reason"]
    assert "--dtype float32" in r["warning"]
    assert r["fp32_need_gb"] > r["free_gb"]


def test_headroom_formula(monkeypatch):
    assert precision.fp32_need_bytes(10**9) == pytest.approx(1.2 * 4e9 + 2 * 2**30)
    need = precision.fp32_need_bytes(10**9)
    _fake(monkeypatch, 10**9, need + 1)
    assert precision.choose_dtype("m", "cuda", None)["dtype"] == "float32"
    _fake(monkeypatch, 10**9, need - 1)
    assert precision.choose_dtype("m", "cuda", None)["dtype"] == "bfloat16"


def test_explicit_dtype_always_wins(monkeypatch):
    _fake(monkeypatch, int(7.6e9), 1 * GB)  # nothing fits, still honoured
    for dt in ("float32", "bfloat16", "float16"):
        r = precision.choose_dtype("m", "cuda", dt)
        assert r["dtype"] == dt and r["chosen"] == "explicit" and "warning" not in r
    _fake(monkeypatch, 1, 1000 * GB)  # everything fits, bf16 asked for
    assert precision.choose_dtype("m", "mps", "bfloat16")["dtype"] == "bfloat16"


def test_cpu_stays_float32_without_asking_memory(monkeypatch):
    def boom(*a):
        raise AssertionError("cpu must not query the model size or memory")

    monkeypatch.setattr(precision, "count_params", boom)
    monkeypatch.setattr(precision, "free_memory", boom)
    r = precision.choose_dtype("m", "cpu", None)
    assert r["dtype"] == "float32" and r["chosen"] == "auto"


def test_estimate_failure_keeps_bf16_and_says_so(monkeypatch):
    monkeypatch.setattr(precision, "count_params", lambda model: (None, "unknown"))
    monkeypatch.setattr(precision, "free_memory", lambda device: (100 * GB, "test"))
    r = precision.choose_dtype("m", "cuda", None)
    assert r["dtype"] == "bfloat16" and "could not estimate the model size" in r["reason"] and r["warning"]
    _fake(monkeypatch, int(1e9), None)  # free memory unreadable
    monkeypatch.setattr(precision, "free_memory", lambda device: (None, "no query"))
    r = precision.choose_dtype("m", "mps", None)
    assert r["dtype"] == "bfloat16" and "could not read free memory" in r["reason"] and "no query" in r["reason"]


def test_free_memory_queries(monkeypatch):
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev=None: (7 * GB, 80 * GB))
    assert precision.free_memory("cuda") == (7 * GB, "torch.cuda.mem_get_info")
    monkeypatch.setattr(torch.mps, "recommended_max_memory", lambda: 48 * GB, raising=False)
    monkeypatch.setattr(torch.mps, "driver_allocated_memory", lambda: 5 * GB, raising=False)
    assert precision.free_memory("mps")[0] == 43 * GB
    monkeypatch.delattr(torch.mps, "recommended_max_memory")  # older torch
    free, why = precision.free_memory("mps")
    assert free is None and "no torch.mps.recommended_max_memory" in why
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev=None: (_ for _ in ()).throw(RuntimeError("no driver")))
    assert precision.free_memory("cuda")[0] is None


def test_param_count_from_safetensors_header_and_meta_config(tmp_path):
    pytest.importorskip("transformers")
    from safetensors.torch import save_file
    from transformers import Qwen3Config, Qwen3ForCausalLM

    d = tmp_path / "ck"
    d.mkdir()
    save_file({"a": torch.zeros(3, 4, dtype=torch.bfloat16), "b": torch.zeros(5)}, str(d / "model.safetensors"))
    assert precision.count_params(str(d)) == (17, "safetensors headers")
    cfg = Qwen3Config(vocab_size=100, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                      num_key_value_heads=1, head_dim=16)
    d2 = tmp_path / "cfg_only"  # config.json and no weights: counted on the meta device
    cfg.save_pretrained(d2)
    n, src = precision.count_params(str(d2))
    assert src == "config (meta device)" and n == sum(p.numel() for p in Qwen3ForCausalLM(cfg).parameters())
    assert precision.count_params("mock-tiny-qwen3") == (0, "test model")


def test_incomplete_sharded_checkpoint_is_not_counted(tmp_path):
    from safetensors.torch import save_file

    save_file({"a": torch.zeros(2)}, str(tmp_path / "model-00001-of-00002.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors",
                                                                                      "b": "model-00002-of-00002.safetensors"}}))
    assert precision._params_from_safetensors(str(tmp_path)) is None  # shard 2 missing: a partial count would pass for a fit


@pytest.mark.parametrize("n_params,free,dtype,chosen", [(int(1e9), 100 * GB, "float32", "auto"), (int(1e12), 1 * GB, "bfloat16", "auto")])
def test_engine_records_precision(monkeypatch, tmp_path, capsys, n_params, free, dtype, chosen):
    """The engine loads the chosen dtype, reports `precision` in info / precision, and warns once on the bf16 fallback."""
    _fake(monkeypatch, n_params, free)
    real = precision.choose_dtype
    monkeypatch.setattr(precision, "choose_dtype", lambda model, device, dt: real(model, "cuda", dt))  # a fake accelerator; the engine stays on cpu
    e = _engine(tmp_path)
    assert e.dtype == dtype and next(e.hf.parameters()).dtype == getattr(torch, dtype)
    p = e.op_info()["precision"]
    assert p["dtype"] == dtype and p["chosen"] == chosen and p["reason"].startswith("fp32 needs")
    assert p["exact_identities"] is (dtype == "float32") and p["noise_floor_reported"] is (dtype == "bfloat16")
    assert e.op_precision()["precision"] == p
    err = capsys.readouterr().err
    if dtype == "bfloat16":
        assert err.count("interpctl warning:") == 1 and "--dtype float32" in err and "fp32 needs" in err
    else:
        assert "interpctl warning" not in err


def test_engine_explicit_and_cpu_default(tmp_path, capsys):
    e = _engine(tmp_path / "a", dtype="bfloat16")
    assert e.dtype == "bfloat16"
    assert e.op_info()["precision"] == {"dtype": "bfloat16", "chosen": "explicit", "reason": "dtype=bfloat16 given", "tf32": False,
                                        "exact_identities": False, "noise_floor_reported": True}
    e = _engine(tmp_path / "b")
    p = e.op_info()["precision"]
    assert e.dtype == "float32" and p["chosen"] == "auto" and p["exact_identities"] is True
    assert "interpctl warning" not in capsys.readouterr().err


# ----------------------------------------------------------------------------- Task 2: noise floor
@pytest.fixture(scope="module")
def e16(tmp_path_factory):
    e = _engine(tmp_path_factory.mktemp("nf16"), dtype="bfloat16")
    two_by_two(e, "a")
    return e


@pytest.fixture(scope="module")
def e32(tmp_path_factory):
    e = _engine(tmp_path_factory.mktemp("nf32"), dtype="float32")
    two_by_two(e, "a")
    return e


SWEEPS = {
    "head_sweep": {"src": "a_TT", "dst": "a_FT", "top": 5},
    "patch_sweep": {"src": "a_TT", "dst": "a_FT"},
    "ablate_sweep": {"ctx": "a_TT", "top": 5},
}


def test_bf16_sweep_reports_noise_floor_and_flags(e16):
    r = e16.call("head_sweep", SWEEPS["head_sweep"])
    assert np.isfinite(r["noise_floor"]) and r["noise_floor"] >= 0
    assert len(r["below_noise"]) == len(r["top"]) and all(isinstance(b, bool) for b in r["below_noise"])
    assert r["n_below_noise"] == sum(r["below_noise"])
    for row, b in zip(r["top"], r["below_noise"]):  # recoveries are compared against noise_floor / |m_src - m_dst|
        assert b == (abs(row[2]) < r["noise_floor"] / abs(r["m_src"] - r["m_dst"]))
    # the number is the SDPA-vs-eager gap of the clean destination metric
    c = e16._get_ctx("a_FT")
    m = e16._metric(c, None)
    sdpa = e16._eval_metric_raw(c, m, [[]])[0]
    e16.hf.set_attn_implementation("eager")
    try:
        eager = e16._eval_metric_raw(c, m, [[]])[0]
    finally:
        e16.hf.set_attn_implementation(e16.attn_impl)
    assert r["noise_floor"] == pytest.approx(abs(sdpa - eager), abs=6e-5)  # call() rounds to 4 decimals


def test_flags_follow_the_floor(e16):
    """A floor above every effect flags every item; a floor of zero flags none (patch_sweep grid, ablate_sweep rows, run, path_patch)."""
    c = e16._get_ctx("a_FT")
    for floor, want in ((1e6, True), (0.0, False)):
        e16._nf_store(c, e16._metric(c, None), floor)
        e16._nf_store(e16._get_ctx("a_TT"), e16._metric(e16._get_ctx("a_TT"), None), floor)
        r = e16.call("patch_sweep", SWEEPS["patch_sweep"])
        assert r["noise_floor"] == floor if floor == 0 else r["noise_floor"] == pytest.approx(floor)
        flat = [b for row in r["below_noise"] for b in row]
        assert flat and all(b is want for b in flat) and r["n_below_noise"] == (len(flat) if want else 0)
        r = e16.call("ablate_sweep", SWEEPS["ablate_sweep"])
        assert all(b is want for b in r["below_noise"])
        r = e16.call("run", {"ctx": "a_TT", "ivs": [{"kind": "zero", "site": "mlp", "layer": 1, "pos": "decision"}]})
        assert r["below_noise"] is want and r["n_below_noise"] == int(want)
        r = e16.call("path_patch", {"src": "a_TT", "dst": "a_FT", "senders": [[0, 0]], "receivers": "logits"})
        assert r["below_noise"] is want and "noise_floor" in r
    e16.cache.clear()  # forget the planted floors


def test_head_part_patch_and_atp_and_state_ops_carry_the_fields(e16):
    r = e16.call("head_part_patch", {"src": "a_TT", "dst": "a_FT", "heads": [[1, 0], [2, 1]]})
    assert r["noise_floor"] == pytest.approx(abs(r["attn_impl_gap"]), abs=1e-4) and "m_dst_sdpa" in r  # existing fields kept
    assert all(set(row["below_noise"]) == set(row["delta"]) for row in r["per_head"])
    assert r["n_below_noise"] == sum(sum(row["below_noise"].values()) for row in r["per_head"])
    r = e16.call("head_part_patch", {"src": "a_TT", "dst": "a_FT", "heads": [[1, 0], [2, 1]], "together": True})
    assert "below_noise" in r["joint"]
    r = e16.call("atp", {"src": "a_TT", "dst": "a_FT", "site": "head", "top": 4})
    assert len(r["below_noise"]) == len(r["top"]) and np.isfinite(r["noise_floor"])
    r = e16.call("compare", {"ctxs": ["a_TT", "a_FT"]})
    assert "noise_floor" in r and "below_noise" not in r
    r = e16.call("path_sweep", {"src": "a_TT", "dst": "a_FT", "receivers": "logits", "top": 3})
    assert len(r["below_noise"]) == len(r["top_effect"]) and r["noise_floor"] >= 0


def test_fp32_reports_nothing(e32):
    for op, args in SWEEPS.items():
        r = e32.call(op, args)
        assert not {"noise_floor", "below_noise", "n_below_noise"} & set(r), op
    r = e32.call("head_part_patch", {"src": "a_TT", "dst": "a_FT", "heads": [[1, 0]]})
    assert "noise_floor" not in r and "below_noise" not in r["per_head"][0]
    assert "_nf_cache" not in e32.__dict__ or not e32._nf_cache  # nothing was measured


def test_noise_floor_is_cached_per_context_metric_and_weights(e16, monkeypatch):
    e = e16
    e.cache.clear()
    e.call("patch_sweep", SWEEPS["patch_sweep"])  # warm the activation cache so the forward counts below compare like with like
    e.__dict__.pop("_nf_cache", None)
    calls = []
    real = e._nf_measure
    monkeypatch.setattr(e, "_nf_measure", lambda c, m, clean=None: (calls.append(c["name"]), real(c, m, clean))[1])
    f0 = e.n_forward
    r1 = e.call("patch_sweep", SWEEPS["patch_sweep"])
    cost1 = e.n_forward - f0
    f0 = e.n_forward
    r2 = e.call("patch_sweep", SWEEPS["patch_sweep"])
    cost2 = e.n_forward - f0
    assert calls == ["a_FT"] and r1["noise_floor"] == r2["noise_floor"]
    assert cost1 - cost2 == 1  # one extra (eager) forward the first time: the clean SDPA value came from the op's own evaluation
    e.call("head_sweep", SWEEPS["head_sweep"])  # same destination context and metric: no new measurement
    assert calls == ["a_FT"]
    e.call("ablate_sweep", SWEEPS["ablate_sweep"])  # another context
    assert calls == ["a_FT", "a_TT"]
    e.call("ablate_sweep", SWEEPS["ablate_sweep"])
    assert calls == ["a_FT", "a_TT"]
    e.call("weights_edit", {"param": "model.layers.1.mlp.down_proj.weight", "op": "scale", "index": [0], "factor": 0.5})
    try:
        e.call("patch_sweep", SWEEPS["patch_sweep"])  # the weights changed: measured again
        assert calls == ["a_FT", "a_TT", "a_FT"]
    finally:
        e.call("weights_reset", {})
    e.call("patch_sweep", SWEEPS["patch_sweep"])
    assert calls[-1] == "a_FT" and len(calls) == 4  # back to the clean weights: a new generation, measured once more
    e.call("patch_sweep", SWEEPS["patch_sweep"])
    assert len(calls) == 4


def test_fp16_also_reports(tmp_path):
    e = _engine(tmp_path, dtype="float16")
    two_by_two(e, "a")
    r = e.call("ablate_sweep", SWEEPS["ablate_sweep"])
    assert r["noise_floor"] >= 0 and len(r["below_noise"]) == len(r["top"])


def test_no_second_path_gives_null_with_note(tmp_path):
    """Gemma-2 runs eager attention throughout (attention softcap): there is no SDPA path to compare with."""
    from interpctl.engine import MOCK_GEMMA2

    e = _engine(tmp_path, dtype="bfloat16", model=MOCK_GEMMA2)
    two_by_two(e, "a")
    r = e.call("ablate_sweep", SWEEPS["ablate_sweep"])
    assert r["noise_floor"] is None and "eager attention throughout" in r["noise_floor_note"] and "below_noise" not in r


def test_help_documents_the_noise_floor(e16):
    h = e16.ops_help()
    for op in ("head_sweep", "patch_sweep", "ablate_sweep", "path_patch", "head_part_patch", "run"):
        assert "Noise floor:" in h[op] and "noise_floor" in h[op], op
    assert "~0.5 logit" in h["head_part_patch"] and "ALWAYS evaluated" in h["head_part_patch"]  # existing text kept
