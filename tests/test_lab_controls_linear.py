"""Controls and the mixer receiver on linear-recurrent toys: mock-linear (HF Qwen3-Next, two pure
delta-rule layers) and mock-mamba2, CPU fp32. controls patch / state / induction / atp with src= / dst=, the built-in pair without them, and path patching with ['mixer', l] receivers (completeness against the plain patch, src == dst exactly 0).
tests/test_lab_controls_fla.py runs the same on the fla mocks (GPU)."""

import numpy as np
import pytest
import torch

from .test_lab_linear import LINEAR, MAMBA, init_toy, iv, tol  # noqa: F401


@pytest.fixture(scope="module", params=[LINEAR, MAMBA])
def eng(request, tmp_path_factory):
    pytest.importorskip("transformers")
    from interpctl.engine import Engine

    try:
        e = Engine(request.param, device="cpu", workdir=str(tmp_path_factory.mktemp("lab_controls_linear")))
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")
    init_toy(e)
    if e.arch.kind[0] == "delta":
        with torch.no_grad():  # long memory and a loud mixer output, as tests/test_lab_state_ops.py
            for m in e.arch.mixer:
                m.A_log.fill_(-3.0)
                m.out_proj.weight.mul_(4.0)
        e.cache.clear()
    return e


def recurrent(e):
    return all(k in ("delta", "dplr") for k in e.arch.kind)


# ------------------------------------------------------------------ controls
def test_controls_patch_with_src_dst_is_exact(eng):
    r = eng.op_controls(which="patch", src="r_src", dst="r_dst")["controls"]["patch"]
    assert r["passed"] and r["identity_max_abs_change"] <= tol(eng, 0.0) and r["full_patch_max_abs_error"] <= 1e-5
    sites = {row[0] for row in r["identity_rows"]}
    assert {"resid", "attn", "head"} <= sites and ("kernel_q" in sites) == recurrent(eng) and ("state_empty" in sites) == recurrent(eng)
    assert ("mlp" in sites) == (eng.arch.mlp[0] is not None)
    assert ("abs_err_without_vfirst" in r["full_patch"][0]) == ("dplr" in eng.arch.kind)  # RWKV-7 only
    assert r["pair"] == "r_src -> r_dst" and "_ctl_src" not in eng.ctx  # the built-in pair was not built


def test_controls_default_builtin_pair(eng):
    r = eng.op_controls(which=["patch", "atp"])
    assert r["controls"]["patch"]["passed"] and r["controls"]["patch"]["pair"] == "_ctl_src -> _ctl_dst"
    assert r["controls"]["atp"]["n_heads"] == min(10, eng.L * eng.H) and r["controls"]["atp"]["spearman"] is not None
    assert r["session"] == {"patch": True, "random": None, "induction": None, "atp": r["passed"]["atp"]}
    assert "_ctl_src" not in eng.ctx and "_ctl_dst" not in eng.ctx


def test_controls_state_passes(eng):
    from interpctl.engine import LabError

    if not recurrent(eng):
        with pytest.raises(LabError, match="not available for"):
            eng.op_controls(which="state", src="r_src", dst="r_dst")
        return
    r = eng.op_controls(which="state", src="r_src", dst="r_dst")["controls"]["state"]
    assert r["passed"], {k: v for k, v in r["checks"].items() if not v}
    assert r["entries"] == [18, 19, 20] and r["readout_pos"] == 23
    for l, p in r["per_layer"].items():
        assert p["recon_rel_err"] <= 1e-5 and p["c2_rel_err"] <= 1e-5 and p["E_vs_effective_keys_rel_err"] <= 1e-5, (l, p)
        assert p["subprop_vs_sub_maxabs"] <= tol(eng, 0.0) and p["conv_tap_none_arg_rel_err"] <= 1e-6 and p["conv_tap_none_logit_rel"] <= 1e-6
    assert set(r["prefix_reuse"]) == {"head_sweep", "kernel_sweep", "state_sweep"}
    assert all(v["max_abs_value"] > 1e-4 and v["max_abs_diff"] <= 1e-5 for v in r["prefix_reuse"].values())
    assert eng.prefix_reuse is True
    assert eng.op_controls(which="state", src="r_src", dst="r_dst")["session"]["patch"] in (True, None)


def test_controls_induction_reports_numbers_and_all_runs(eng):
    from interpctl.engine import LabError

    if eng.arch.family == "hf_mamba2":
        with pytest.raises(LabError, match="not available for hf_mamba2"):
            eng.op_controls(which="induction")
        out = eng.op_controls(which="all", src="r_src", dst="r_dst")["controls"]
        assert set(out) == {"patch", "random", "atp"}
        return
    out = eng.op_controls(which="all", src="r_src", dst="r_dst")["controls"]
    assert set(out) == {"patch", "random", "induction", "atp"} | ({"state"} if recurrent(eng) else set())
    ind = out["induction"]  # a random model may fail it; the numbers are what counts
    S = ind["top_heads"]
    assert len(S) == 3 and all(0.0 <= s <= 1.0 for _, _, s in S) and ind["max_score"] >= S[0][2] - 1e-3 and ind["chance_score"] == 1 / 80
    assert np.isfinite([ind["copy_gain"], ind["ablate_top_k_drop"]]).all()
    assert out["patch"]["passed"] and out.get("state", {"passed": True})["passed"]


def test_induction_matrix_is_the_implicit_attention_share(eng):
    if not recurrent(eng):
        pytest.skip("delta / DPLR layers")
    from interpctl.ops_state import arch_ia

    rng = np.random.default_rng(0)
    s = [int(x) for x in rng.integers(1000, 5000, 12)]
    row = s + s
    S = eng._induction_matrix([row], 12)
    caps = eng._state_capture(row, [0, 1])[0]
    cn = eng._canon_layer(1, caps[1])
    assert S.shape == (2, eng.H) and (S >= 0).all() and (S <= 1).all() and S[1].max() > 0
    # the same formula by hand: mean over the second-copy positions of |a_{t,t-p+1}| / sum_j |a_{t,j}|
    ref = np.mean([(arch_ia(cn, tt)[0].abs()[:, tt - 11] / arch_ia(cn, tt)[0].abs().sum(-1)).numpy() for tt in range(12, 24)], 0)
    assert np.abs(S[1] - ref).max() <= 1e-6


def test_controls_argument_errors(eng):
    from interpctl.engine import LabError

    with pytest.raises(LabError, match="both src= and dst="):
        eng.op_controls(which="patch", src="r_src")
    eng.op_ctx_add("short", ids=eng.ctx["r_dst"]["ids"][:10], metric={"suffix": "", "a": " yes", "b": " no"})
    with pytest.raises(LabError, match="same length"):
        eng.op_controls(which="patch", src="short", dst="r_dst")
    with pytest.raises(LabError, match="unknown controls"):
        eng.op_controls(which="nope")
    eng.ctx.pop("short")


# ------------------------------------------------------------------ mixer receiver
def full_receivers(e, l0):
    mix = [["mixer", l] for l in range(l0 + 1, e.L)]
    mlp = [["mlp", l] for l in range(l0, e.L)] if e.arch.mlp[0] is not None else []
    return mix + mlp + ["logits"]


@pytest.mark.parametrize("l0,h", [(0, 0), (0, 1)])
def test_mixer_receivers_complete_the_head_patch(eng, l0, h):
    r = eng.op_path_patch("r_src", "r_dst", [[l0, h]], full_receivers(eng, l0), sender_pos="all", receiver_pos="all", kv_pos="all")
    plain = eng.op_head_sweep("r_src", "r_dst", pos="all", heads=[[l0, h]], together=True)["recovery"]
    den = r["m_src"] - r["m_dst"]
    # compared as metric changes: on mock-mamba2 den is -0.02, which would magnify float32 rounding 40 times in the recoveries
    assert abs(r["effect"] - plain * den) <= 1e-5 and abs(den) > 1e-3 and abs(r["effect"]) > 1e-4
    assert {"kind": "mixer", "layer": 1} in r["receivers"]


def test_mixer_receivers_complete_an_mlp_sender(eng):
    if eng.arch.mlp[0] is None:
        pytest.skip("no MLP")
    rec = [["mixer", 1], ["mlp", 1], "logits"]
    r = eng.op_path_patch("r_src", "r_dst", [["mlp", 0]], rec, receiver_pos="all")
    c = eng.ctx["r_dst"]
    m = eng._metric(c, None)
    plain = eng._eval_metric(c, m, [[], eng._resolve_ivs(c, [iv("mlp", 0, "r_src")])])
    assert abs(r["m_patched"] - plain[1]) <= 1e-5


def test_mixer_receiver_src_equals_dst_is_exactly_zero(eng):
    for rec in ([["mixer", 1]], full_receivers(eng, 0)):
        r = eng.op_path_patch("r_dst", "r_dst", [[0, 0], [0, 1]], rec, receiver_pos="all")
        assert r["effect"] == 0.0 and r["m_patched"] == r["m_dst"]


def test_single_mixer_receiver_is_a_proper_subpath(eng):
    one = eng.op_path_patch("r_src", "r_dst", [[0, 0], [0, 1]], [["mixer", 1]], receiver_pos="all")
    everything = eng.op_path_patch("r_src", "r_dst", [[0, 0], [0, 1]], full_receivers(eng, 0), receiver_pos="all")
    assert one["effect"] != 0.0 and abs(one["effect"] - everything["effect"]) > 1e-6
    sw = eng.op_path_sweep("r_src", "r_dst", [["mixer", 1]], receiver_pos="all")
    assert sw["n_senders"] == eng.H and np.isfinite(np.load(sw["array"])[0, :eng.H]).all()


def test_mixer_receiver_errors(eng):
    from interpctl.engine import LabError

    with pytest.raises(LabError, match="out of range"):
        eng.op_path_patch("r_src", "r_dst", [[0, 0]], [["mixer", 5]])
    with pytest.raises(LabError, match="senders must come before"):
        eng.op_path_patch("r_src", "r_dst", [[1, 0]], [["mixer", 1]])
    if eng.arch.kind[1] != "softmax":
        with pytest.raises(LabError, match=r"\[\"mixer\", l\]"):
            eng.op_path_patch("r_src", "r_dst", [[0, 0]], [[1, 0, "q"]])
    else:  # the mixer receiver already covers q/k/v: combining them would double-count the delta
        with pytest.raises(LabError, match="overlap"):
            eng.op_path_patch("r_src", "r_dst", [[0, 0]], [["mixer", 1], [1, 0, "q"]])
