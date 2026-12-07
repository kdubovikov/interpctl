"""Kernel dispatcher, kernel interventions and kernel_sweep on mock-linear (HF Qwen3-Next, two
pure delta-rule layers, CPU fp32): identities are exact between rows of one batch. tests/test_lab_state_fla.py runs the same
checks on the fla mocks (GPU: identities hold to 1e-5 instead of exactly)."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from interpctl.recurrent import gdn  # noqa: E402

from .test_lab_linear import init_toy, tol  # noqa: E402

SITES = ["k:q", "k:k", "k:v", "k:g", "k:beta", "k:o", "k:x"]


@pytest.fixture(scope="module", params=["mock-linear"])
def eng(request, tmp_path_factory):
    pytest.importorskip("transformers")
    from interpctl.engine import Engine

    try:
        e = Engine(request.param, device="cpu", workdir=str(tmp_path_factory.mktemp("lab_state")))
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")
    init_toy(e)
    return e


def same(e, a, b):
    """Rows of one batch agree: exactly on CPU, to 1e-5 on a GPU (tol)."""
    return float((a - b).abs().max()) <= tol(e, 0.0)


def delta_only(e):
    if e.arch.kind[0] != "delta":
        pytest.skip("delta-rule layers only (beta, gdn.states replay)")


def alllp(e, ids=None):
    ids = ids or e.ctx["r_dst"]["ids"]
    return [list(range(len(ids)))]


def kiv(arg, l, src="r_dst", pos="all", heads=None):
    return {"kind": "kernel", "arg": arg, "layer": l, "pos": pos, "heads": heads, "src": src}


def capture(e, name, l):
    ids = e.ctx[name]["ids"]
    _, got = e._forward([ids], [[]], capture={s: [l] for s in SITES}, lp_pos=[[]])
    return {s[2:]: got[s][l] for s in SITES}


def canon_beta(e, l, beta):
    """The kernel's raw beta -> post-sigmoid beta as gdn.states expects (fla Gated DeltaNet applies the sigmoid inside the kernel)."""
    m = e.arch.mixer[l]
    if type(m).__name__ == "GatedDeltaNet" and e.arch.family == "fla_delta":
        return beta.float().sigmoid() * (2 if getattr(m, "allow_neg_eigval", False) else 1)
    return beta


def test_dispatcher_without_spec_is_bit_identical(eng):
    c = eng.ctx["r_dst"]
    ids = c["ids"]
    with_d, _ = eng._forward([ids], [[]], lp_pos=alllp(eng))
    cap_d, got = eng._forward([ids], [[]], capture={s: [0, 1] for s in SITES}, lp_pos=alllp(eng))
    eng._remove_kernels()
    try:
        ref, _ = eng._forward([ids], [[]], lp_pos=alllp(eng))
    finally:
        eng._install_kernels()
    assert torch.equal(with_d[0], ref[0]) and torch.equal(cap_d[0], ref[0])  # same batch shape: bit-identical on any device
    assert got["k:o"][0].shape == (1, 24, eng.H, eng.hd) and got["k:x"][1].shape == (1, 24, eng.d)
    assert eng.arch.kind[0] == "dplr" or got["k:beta"][0].shape[:2] == (1, 24)
    assert eng._plain_forward()  # the dispatcher's own hooks do not disable prefix reuse
    h = eng.hf.lm_head.register_forward_hook(lambda *a: None)
    try:
        assert not eng._plain_forward()  # a foreign hook still does
    finally:
        h.remove()


@pytest.mark.parametrize("arg", ["q", "k", "v", "beta", "o"])
def test_identity_overrides_are_exact(eng, arg):
    if arg == "beta":
        delta_only(eng)
    c = eng.ctx["r_dst"]
    for l in range(eng.L):
        for pos in ("all", [7], [23], [3, 4, 5]):
            riv = eng._resolve_ivs(c, [kiv(arg, l, pos=pos)])
            lp, _ = eng._forward([c["ids"]] * 2, [[], riv], lp_pos=alllp(eng) * 2)
            assert same(eng, lp[0], lp[1]), (arg, l, pos)
        riv = eng._resolve_ivs(c, [kiv(arg, l, pos="all", heads=[1])])  # head subset, own values
        lp, _ = eng._forward([c["ids"]] * 2, [[], riv], lp_pos=alllp(eng) * 2)
        assert same(eng, lp[0], lp[1])


@pytest.mark.parametrize("arg", ["q", "k", "v", "beta", "o"])
def test_donor_override_changes_logits_and_zero_runs(eng, arg):
    if arg == "beta":
        delta_only(eng)
    c = eng.ctx["r_dst"]
    riv = eng._resolve_ivs(c, [kiv(arg, 0, "r_src", pos=[10])])
    zero = eng._resolve_ivs(c, [{"kind": "kernel", "arg": arg, "layer": 0, "pos": [10], "zero": True}])
    lp, _ = eng._forward([c["ids"]] * 3, [[], riv, zero], lp_pos=alllp(eng) * 3)
    assert same(eng, lp[0][:10], lp[1][:10]) and same(eng, lp[0][:10], lp[2][:10])  # causal: nothing before the edit moves
    assert (lp[0][10:] - lp[1][10:]).abs().max() > 1e-4 and (lp[0][10:] - lp[2][10:]).abs().max() > 1e-4


def test_donor_q_in_last_layer_is_the_state_read(eng):
    delta_only(eng)
    l, t = eng.L - 1, 13
    c = eng.ctx["r_dst"]
    riv = eng._resolve_ivs(c, [kiv("q", l, "r_src", pos=[t])])
    lp, _ = eng._forward([c["ids"]] * 2, [[], riv], lp_pos=alllp(eng) * 2)
    assert same(eng, lp[0][:t], lp[1][:t]) and (lp[0][t] - lp[1][t]).abs().max() > 1e-4
    _, got = eng._forward([c["ids"]], [riv], capture={"k:o": [l]}, lp_pos=[[]])
    host, donor = capture(eng, "r_dst", l), capture(eng, "r_src", l)
    host["beta"] = canon_beta(eng, l, host["beta"])
    S_t = gdn.states({"args": tuple(host[n] for n in ("q", "k", "v", "g", "beta"))}, [t])[t]  # [1, H, dk, dv]
    q_new = gdn.prep(donor["q"], host["k"], host["v"], host["g"], host["beta"])[0][:, :, t]  # donor's normalised read vector
    want = torch.einsum("bhk,bhkv->bhv", q_new, S_t)
    assert (got["k:o"][l][:, t] - want).abs().max() <= 1e-5 and want.abs().max() > 1e-3


def test_output_override_matches_gdn_readout(eng):
    delta_only(eng)
    l, t, h = eng.L - 1, 9, 1
    c = eng.ctx["r_dst"]
    riv = eng._resolve_ivs(c, [kiv("o", l, "r_src", pos=[t], heads=[h])])
    _, got = eng._forward([c["ids"]], [riv], capture={"attn": [l]}, lp_pos=[[]])
    host, donor = capture(eng, "r_dst", l), capture(eng, "r_src", l)
    o = host["o"][:, t].clone()  # [1, H, dv]
    o[:, h] = donor["o"][:, t, h]
    m = eng.arch.mixer[l]
    dev = next(m.parameters()).device  # captures are CPU fp32
    z = gdn.gate_z(m, host["x"].to(dev))
    z = None if z is None else z[:, t]  # fla DeltaNet has no output gate
    with torch.no_grad():
        want = gdn.readout(m, o.to(dev), z).float().cpu()
    assert (want - got["attn"][l][:, t].float().cpu()).abs().max() <= 1e-5


@pytest.mark.parametrize("arg", ["q", "k", "v", "beta", "o"])
def test_kernel_sweep_prefix_reuse_on_vs_off(eng, arg):
    if arg == "beta":
        delta_only(eng)
    on = eng.op_kernel_sweep("r_src", "r_dst", arg=arg, per_head=True)
    on_l = eng.op_kernel_sweep("r_src", "r_dst", arg=arg)
    eng.prefix_reuse = False
    try:
        off = eng.op_kernel_sweep("r_src", "r_dst", arg=arg, per_head=True)
        off_l = eng.op_kernel_sweep("r_src", "r_dst", arg=arg)
    finally:
        eng.prefix_reuse = True
    a, b = np.load(on["array"]), np.load(off["array"])
    assert a.shape == (eng.L, eng.H) and np.isfinite(a).all() and np.abs(a).max() > 1e-4
    assert np.abs(a - b).max() <= 1e-5 and np.abs(np.load(on_l["array"]) - np.load(off_l["array"])).max() <= 1e-5
    assert on["prefix_reuse"] is True and off["prefix_reuse"] is False and on_l["prefix_reuse"] is True


def test_kernel_sweep_shapes(eng):
    r = eng.op_kernel_sweep("r_src", "r_dst", arg="o", heads=[[0, 0], [1, 1]], together=True)
    assert isinstance(r["recovery"], float)
    r2 = eng.op_kernel_sweep("r_src", "r_dst", arg="o", sets={"all": [0, 1], "first": [0]})
    r1 = eng.op_kernel_sweep("r_src", "r_dst", arg="o")["recovery"]
    assert abs(r2["sets"]["first"] - r1[0]) <= tol(eng, 0.0, 2e-3) and abs(r2["sets"]["all"]) > 1e-3  # a one-layer set is that layer's sweep entry
    r3 = eng.call("kernel_sweep", {"src": "r_src", "dst": "r_dst", "arg": "q", "heads": [[0, 0]]})  # server path
    assert r3["per_head"][0][:2] == [0, 0]


def test_head_part_patch_query_equals_kernel_sweep_entry(eng):
    t = tol(eng, 0.0)
    eng.prefix_reuse = False  # the sweep and the single evaluation then run the same whole rows
    try:
        sw = np.load(eng.op_kernel_sweep("r_src", "r_dst", arg="q", per_head=True)["array"])
        ow = np.load(eng.op_kernel_sweep("r_src", "r_dst", arg="o", per_head=True)["array"])
        for l, h in [(0, 0), (0, 1), (1, 0), (1, 1)]:
            r = eng.op_head_part_patch("r_src", "r_dst", [[l, h]], parts=["query", "output"])["per_head"][0]
            assert abs(r["recovery"]["query"] - sw[l, h]) <= t and abs(r["recovery"]["output"] - ow[l, h]) <= t
        j = eng.op_head_part_patch("r_src", "r_dst", [[0, 0], [1, 1]], parts=["query"], together=True)["joint"]
        assert abs(j["recovery"]["query"] - eng.op_kernel_sweep("r_src", "r_dst", arg="q", heads=[[0, 0], [1, 1]], together=True)["recovery"]) <= 1e-12
    finally:
        eng.prefix_reuse = True


def test_part_patch_refusals(eng):
    from interpctl.engine import LabError

    for part in ("pattern", "key", "value", "pattern+value"):
        with pytest.raises(LabError, match=f"{eng.arch.family}.*no attention pattern.*state"):
            eng.op_head_part_patch("r_src", "r_dst", [[0, 0]], parts=[part])
    with pytest.raises(LabError, match="arg must be"):
        eng._resolve_ivs(eng.ctx["r_dst"], [kiv("w", 0)])
    with pytest.raises(LabError, match="out of range"):
        eng._resolve_ivs(eng.ctx["r_dst"], [kiv("q", 0, heads=[5])])


def test_state_writes_split_calls_per_row(eng):
    """The dispatcher's per-row state functions equal gdn.hooked's writes; rows without a write get the identity (the split only re-associates the chunked kernel)."""
    delta_only(eng)
    ids = eng.ctx["r_dst"]["ids"]
    p, f = 11, (lambda S: S + 0.5)
    T = len(ids)
    cp = lambda r: [x.float().cpu() for x in r[0]]  # lp rows may live on the GPU
    with torch.no_grad(), gdn.hooked(eng.hf, writes={1: [(p, f)]}):
        ref = eng.hf(input_ids=torch.tensor([ids], device=eng.device), use_cache=False).logits[0].float().log_softmax(-1).cpu()
    clean = cp(eng._forward([ids], [[]], lp_pos=alllp(eng)))
    with eng._kernel_state({1: [(1, p, f)]}):
        lp = cp(eng._forward([ids] * 2, [[], []], lp_pos=alllp(eng) * 2))
    assert (lp[0] - clean[0]).abs().max() <= 1e-5 and (lp[1] - ref).abs().max() <= 1e-5 and (lp[1] - clean[0]).abs().max() > 1e-3
    with eng._kernel_state({0: [(0, 0, lambda S: S), (0, T, lambda S: S)], 1: [(0, 5, lambda S: S), (0, 6, lambda S: S)]}):
        ident = cp(eng._forward([ids], [[]], lp_pos=alllp(eng)))
    assert (ident[0] - clean[0]).abs().max() <= 1e-5  # identity writes only re-associate the chunked kernel
    with eng._kernel_state({1: [(0, p, f), (1, p + 2, f)]}):  # two rows, different positions: each as if alone
        both = cp(eng._forward([ids] * 2, [[], []], lp_pos=alllp(eng) * 2))
    with eng._kernel_state({1: [(0, p, f)]}):
        one = cp(eng._forward([ids], [[]], lp_pos=alllp(eng)))
    assert (both[0] - one[0]).abs().max() <= 1e-5


def test_kernel_ivs_on_mamba2(tmp_path):
    """Mamba2's chunk scan sits behind the dispatcher (kernel ivs q / k / v / o; tests/test_lab_head_geometry.py); beta and
    state ivs stay refused, and the dispatcher hook does not count as a foreign hook."""
    from interpctl.engine import Engine, LabError

    try:
        e = Engine("mock-mamba2", device="cpu", workdir=str(tmp_path))
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")
    init_toy(e)
    assert len(e._korig) == 1 and e._plain_forward()
    assert len(e.op_kernel_sweep("r_src", "r_dst")["recovery"]) == e.L
    assert e._resolve_ivs(e.ctx["r_dst"], [kiv("q", 0)])[0]["arg"] == "q"
    with pytest.raises(LabError, match="kernel arg"):
        e._resolve_ivs(e.ctx["r_dst"], [kiv("beta", 0)])
    with pytest.raises(LabError, match="not available for hf_mamba2"):
        e._resolve_ivs(e.ctx["r_dst"], [{"kind": "state", "layer": 0, "entries": [3]}])


def test_generate_kernel_ivs_apply_to_context_only(eng):
    from interpctl.engine import LabError

    r = eng.op_generate("r_dst", n=2, ivs=[kiv("q", 0, pos="all")], every_step=True)  # pos="all" no longer implies new tokens
    assert r["n_new"] == 2
    with pytest.raises(LabError, match="kernel"):
        eng.op_generate("r_dst", n=2, ivs=[{**kiv("q", 0, pos="all"), "new": True}], every_step=True)


@pytest.mark.parametrize("l", [-1, 99])
def test_kernel_iv_layer_range_checked(eng, l):
    from interpctl.engine import LabError

    c = eng.ctx["r_dst"]
    with pytest.raises(LabError, match="out of range"):
        eng._resolve_ivs(c, [{"kind": "kernel", "arg": "o", "layer": l, "pos": "all", "zero": True}])
    with pytest.raises(LabError, match="out of range"):
        eng._resolve_ivs(c, [kiv("q", l, "r_src")])
