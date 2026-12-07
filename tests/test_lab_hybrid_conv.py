"""On the CPU mock `mock-hybrid` (HF Qwen3.5: linear / full / linear):
conv_tap resolves HF Qwen3.5's joint conv over `in_proj_qkv` (no `in_proj_qkvz`), and `controls which=state` runs on a hybrid
(the state checks on its linear layers, the key-mask identity on its softmax layer, no prefix-reuse rows)."""

import pytest
import torch

from .test_lab_hybrid import LIN, SOFT, eng  # noqa: F401


def test_conv_tap_on_qwen35_in_proj_qkv(eng):
    m = eng.arch.mixer[LIN]
    assert hasattr(m, "in_proj_qkv") and not hasattr(m, "in_proj_qkvz")
    ids = eng.ctx["a"]["ids"]
    T = len(ids)
    for l in (0, LIN):
        cap = eng._state_capture(ids, [l])[0][l]
        x, pp = cap["x"].to(eng.device, eng.hf.dtype), torch.arange(T)[None]
        for g in ("q", "k", "v"):
            ref = cap[g][0]
            assert float((eng._conv_arg(l, g, None, x, pp)[0] - ref).norm() / ref.norm()) <= 1e-6, (l, g)
            d3 = eng._conv_arg(l, g, -3, x, torch.tensor([[12]]))[0] - ref[12:13]
            assert float(d3.norm()) > 1e-4 * float(ref[12].norm()), (l, g)  # tap -3 zeroed moves the argument
    c = eng.ctx["a"]
    iv = {"kind": "conv_tap", "layer": LIN, "arg": "k", "tap": None, "pos": "all", "input": "live"}
    lp = eng._forward([ids] * 2, [[], eng._resolve_ivs(c, [iv])], lp_pos=[list(range(T))] * 2)[0]
    assert float((lp[0] - lp[1]).abs().max()) <= 1e-5


def test_controls_state_on_a_hybrid(eng):
    r = eng.op_controls(which="state", src="a", dst="b")["controls"]["state"]
    assert r["passed"], {k: v for k, v in r["checks"].items() if not v}
    pl = r["per_layer"]
    assert sorted(pl) == [0, SOFT, LIN] and pl[SOFT]["kind"] == "softmax" and pl[LIN]["kind"] == "delta"
    for l in (0, LIN):
        p = pl[l]
        assert p["recon_rel_err"] <= 1e-5 and p["c2_rel_err"] <= 1e-5 and p["E_vs_effective_keys_rel_err"] <= 1e-5, (l, p)
        assert p["conv_tap_none_arg_rel_err"] <= 1e-6 and p["conv_tap_none_logit_rel"] <= 1e-6
    assert pl[SOFT]["keymask_rel_err"] <= 1e-5 and pl[SOFT]["keymask_removed_p"] > 1e-3
    assert r["checks"]["softmax_keymask_identity"] and r["prefix_reuse"] == {}


def test_controls_all_on_a_hybrid_does_not_add_state(eng):
    from interpctl.ops_claim import STATE_CONTROL

    out = eng.op_controls(which="patch", src="a", dst="b")
    assert STATE_CONTROL not in out["controls"]


def test_controls_state_still_refused_without_linear_layers(eng, monkeypatch):
    from interpctl.engine import LabError

    monkeypatch.setattr(eng.arch, "kind", ["softmax"] * len(eng.arch.kind))
    with pytest.raises(LabError, match="not available"):
        eng.op_controls(which="state", src="a", dst="b")
