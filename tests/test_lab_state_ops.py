"""State-level ops on mock-linear (HF Qwen3-Next, two pure delta-rule layers, CPU fp32): state_attn
(exact implicit attention, per-source DLA), state ivs (post-pair / propagated / random removal), conv_tap ivs, state_sweep,
conv_sweep and the head_sources / attn branches. tests/test_lab_state_ops_fla.py runs the same tests on the fla mocks (GPU) and
adds the fla transformer's kvmask branches and the real-script comparisons."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from interpctl.recurrent import xarch  # noqa: E402

from interpctl.ops_state import KSITES  # noqa: E402

from .test_lab_linear import init_toy, tol  # noqa: E402


@pytest.fixture(scope="module", params=["mock-linear"])
def eng(request, tmp_path_factory):
    pytest.importorskip("transformers")
    from interpctl.engine import Engine

    try:
        e = Engine(request.param, device="cpu", workdir=str(tmp_path_factory.mktemp("lab_state_ops")))
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")
    init_toy(e)
    with torch.no_grad():  # long memory and a loud mixer output: entries stay readable ~20 tokens and move the logits
        for m in e.arch.mixer:
            m.A_log.fill_(-3.0)
            m.out_proj.weight.mul_(4.0)
    e.cache.clear()
    return e


def delta_only(e):
    if e.arch.kind[0] != "delta":
        pytest.skip("delta-rule layers only (beta)")


def siv(l, entries, at="end", **kw):
    return {"kind": "state", "layer": l, "entries": entries, "at": at, **kw}


def lp_rows(e, rows_ivs, ids=None, writes=None):
    """Log-probs at every position of one row per iv list (the same ids), one batch."""
    ids = ids or e.ctx["r_dst"]["ids"]
    c = e.ctx["r_dst"]
    riv = [e._resolve_ivs(c, ivs) for ivs in rows_ivs]
    if writes:
        with e._kernel_state(writes):
            return e._forward([ids] * len(riv), riv, lp_pos=[list(range(len(ids)))] * len(riv))[0]
    return e._forward([ids] * len(riv), riv, lp_pos=[list(range(len(ids)))] * len(riv))[0]


def o_rows(e, rows_ivs, l, writes=None):
    """Kernel output [rows, T, H, dv] of layer l for each iv list."""
    ids = e.ctx["r_dst"]["ids"]
    c = e.ctx["r_dst"]
    riv = [e._resolve_ivs(c, ivs) for ivs in rows_ivs]
    run = lambda: e._forward([ids] * len(riv), riv, capture={"k:o": [l]}, lp_pos=[[]] * len(riv))[1]["k:o"][l]  # noqa: E731
    if writes:
        with e._kernel_state(writes):
            return run()
    return run()


def canon_of(e, name, l):
    cap = e._state_capture(e.ctx[name]["ids"], [l])[0][l]
    return cap, e._canon_layer(l, cap)


def test_state_attn_reconstructs_every_head_and_dla_sums(eng):
    c = eng.ctx["r_dst"]
    dla = np.load(eng.op_dla("r_dst")["array"])  # [L, H] frozen-norm DLA of the actual head outputs
    for l in range(eng.L):
        r = eng.op_state_attn("r_dst", l, "all")
        assert r["kind"] == "implicit" and len(r["per_head"]) == eng.H
        assert r["totals"]["recon_rel_err"] <= 1e-5, (l, r["totals"])
        for h, p in enumerate(r["per_head"]):
            assert abs(p["dla_sum"] - p["dla_actual"]) <= 1e-5 * max(1.0, abs(p["dla_actual"])), (l, h, p)
            assert abs(p["dla_actual"] - dla[l, h]) <= 1e-4 * max(1.0, abs(dla[l, h]))  # = op_dla's per-head attribution
        assert np.load(r["array"]).shape == (eng.H, len(r["spans"]))
        r1 = eng.op_state_attn("r_dst", l, 1)
        assert r1["totals"]["recon_rel_err"] <= 1e-5 and abs(r1["totals"]["dla_sum"] - r1["totals"]["dla_actual"]) <= 1e-5 * max(1.0, abs(r1["totals"]["dla_sum"]))
        t1 = r1["totals"]  # the per-source dla (bonus booked to the query token) + RWKV-7's GroupNorm bias term = the head's dla
        assert abs(sum(s["dla"] for s in r1["spans"]) + t1["bias_dla"] - t1["dla_sum"]) <= 1e-5 * max(1.0, abs(t1["dla_sum"]))
    assert len(c["ids"]) == 24


def test_state_attn_a_equals_implicit_attn_x_exactly(eng):
    delta_only(eng)
    T, l, h = len(eng.ctx["r_dst"]["ids"]), 1, 1
    cap, _ = canon_of(eng, "r_dst", l)
    beta = eng._beta_canon(l, cap["beta"])
    want = xarch.implicit_attn_x({"args": (cap["q"], cap["k"], cap["v"], cap["g"], beta)}, T - 1)[0][0, h]  # [t+1]
    r = eng.op_state_attn("r_dst", l, h, top=T)
    got = {x["pos"]: x["a"] for x in r["tokens"]}
    assert len(got) == T and all(got[j] == float(want[j]) for j in range(T))
    for x in r["tokens"]:  # the factors: a_{t,j} = <k~_j(t), q_t> = cos * |k~| * |q|, beta in (0, 1)
        assert 0 < x["beta"] < 1 and x["retention"] > 0 and abs(x["cos"]) <= 1 + 1e-5 and abs(x["av_norm"] - abs(x["a"]) * float(cap["v"][0, x["pos"], h].norm())) <= 1e-5


def test_state_attn_multi_query_and_by_span(eng):
    r = eng.op_state_attn("r_dst", 0, 0, query=[20, 23], by="span")
    assert "tokens" not in r and r["totals"]["recon_rel_err"] <= 1e-5 and len(r["query"]) == 2
    assert abs(r["totals"]["dla_sum"] - r["totals"]["dla_actual"]) <= 1e-5 * max(1.0, abs(r["totals"]["dla_sum"]))


def test_head_sources_and_attn_delegate_to_state_attn(eng):
    r = eng.op_head_sources("r_dst", 1, 0)
    assert r["kind"] == "implicit" and r["totals"]["recon_rel_err"] <= 1e-5 and "tokens" in r
    a = eng.op_attn("r_dst")
    assert a["kind"] == "implicit" and a["spans"] == ["a"]
    A, S = np.load(a["array"]), np.load(a["array_signed"])
    assert A.shape == S.shape == (eng.L, eng.H, 1) and (A >= 0).all() and (A <= 1 + 1e-6).all()
    r = eng.call("state_attn", {"ctx": "r_dst", "layer": 0, "head": 0})  # server path
    assert r["totals"]["recon_rel_err"] <= 1e-5


@pytest.mark.parametrize("l", [0, 1])
def test_removal_changes_o_by_minus_implicit_attention(eng, l):
    """Single-layer removal: o_t changes by -sum_J a_{t,j} v_j at every t >= P (relative <= 1e-5); the P-1 reads are untouched."""
    J, P, T2 = [5, 8, 9], 10, 14  # reads P .. T2 - 1 (the decay of this toy leaves nothing of an entry after ~5 tokens)
    cap, cn = canon_of(eng, "r_dst", l)
    o = o_rows(eng, [[], [siv(l, J)]], l)
    a = torch.stack([xarch._ia(cn, t)[0][:, J] for t in range(P, T2)], 1)  # [H, T2-P, |J|]
    pred = -torch.einsum("htj,hjv->thv", a, cn[2][0][:, J])
    act = o[1, P:T2] - o[0, P:T2]
    assert (o[1, :P] - o[0, :P]).abs().max() <= tol(eng, 0.0, 1e-5)
    assert (act - pred).norm() <= 1e-5 * pred.norm() and pred.norm() > 1e-4
    near = [siv(l, [20, 21])]  # close enough to the readout position (23) that the change is not decayed away
    assert eng._do_t_check(eng.ctx["r_dst"], eng._metric(eng.ctx["r_dst"], None), l, near, "remove") <= 1e-5


def test_removal_e_comes_from_live_arguments(eng):
    """With layer 0 also edited, layer 1's E is the effective-key sum of the *edited* forward's arguments."""
    J = [11, 12]
    e0, e01 = [siv(0, J)], [siv(0, J), siv(1, J)]
    ids, c = eng.ctx["r_dst"]["ids"], eng.ctx["r_dst"]
    r0, r01 = (eng._resolve_ivs(c, i) for i in (e0, e01))
    names = KSITES[eng.arch.kind[1]]
    _, got = eng._forward([ids, ids], [r0, r01], capture={f"k:{n}": [1] for n in names}, lp_pos=[[], []])
    cap = {n: got[f"k:{n}"][1][:1] for n in names if 1 in got[f"k:{n}"]}  # row 0: layer 1's live arguments (identical in both rows)
    cn = eng._canon_layer(1, cap)
    t = 14
    a = xarch._ia(cn, t)[0][:, J]
    pred = -torch.einsum("hj,hjv->hv", a, cn[2][0][:, J])
    act = got["k:o"][1][1, t] - got["k:o"][1][0, t]
    assert (act - pred).norm() <= 1e-5 * pred.norm() and pred.norm() > 1e-4
    # and E itself is the effective-key sum: E = sum_j k~_j(P-1) v_j^T with k~ carried by explicit transitions
    q, k, v, d, u, w = cn
    P, E = 13, eng._entries_E(cn, 0, J, 13)
    kt = {j: k[0, :, j] for j in J}
    for i in range(J[0] + 1, P):
        for j in J:
            if j < i:
                kt[j] = d[0, :, i] * kt[j] + u[0, :, i] * (kt[j] * w[0, :, i]).sum(-1, keepdim=True)
    ref = sum(kt[j][..., None] * v[0, :, j, None, :] for j in J)
    assert (E[0] - ref).norm() <= 1e-5 * ref.norm()


def test_at_max_plus_one_equals_end_and_propagation(eng):
    J = [9, 10]
    lp = lp_rows(eng, [[siv(1, J)], [siv(1, J, at=11)], [siv(1, J, at=13)], []])
    assert torch.equal(lp[0], lp[1])  # at = max J + 1 is 'end': max abs 0.0
    assert (lp[0][11:13] - lp[3][11:13]).abs().max() > 1e-4 and (lp[2][:13] - lp[3][:13]).abs().max() <= tol(eng, 0.0, 1e-5)  # nothing moves before the read at P
    assert (lp[2][11:13] - lp[0][11:13]).abs().max() > 1e-4  # the propagated removal leaves the reads before P alone ...
    assert (lp[2][14:] - lp[0][14:]).abs().max() <= 1e-5  # ... and afterwards equals the post-pair one (layer 1 is the last: only a token shift in its FFN (RWKV-7) carries position 12 to 13)
    from interpctl.engine import LabError

    with pytest.raises(LabError, match="after the last entry"):
        eng._resolve_ivs(eng.ctx["r_dst"], [siv(1, J, at=6)])


def test_empty_entries_and_empty_heads_are_exact_noops(eng):
    c = eng.ctx["r_dst"]
    for iv in (siv(0, []), siv(0, None), siv(0, [5, 6], heads=[]), siv(1, {"range": [9, 9]})):
        assert eng._resolve_ivs(c, [iv]) == []  # dropped: no split, no spec
    lp = lp_rows(eng, [[], [siv(0, []), siv(1, [5], heads=[])]])
    assert torch.equal(lp[0], lp[1])
    all_h = lp_rows(eng, [[siv(1, [5, 6])], [siv(1, [5, 6], heads=list(range(eng.H)))]])
    assert torch.equal(all_h[0], all_h[1])
    one = lp_rows(eng, [[siv(1, [5, 6])], [siv(1, [5, 6], heads=[0])]])
    assert (one[0][8:] - one[1][8:]).abs().max() > 1e-6


def test_random_mode_keeps_frobenius_norm_per_head(eng):
    cap, cn = canon_of(eng, "r_dst", 0)
    c = eng.ctx["r_dst"]
    J = [5, 6, 9]
    for heads in (None, [1]):
        iv = eng._resolve_ivs(c, [siv(0, J, mode="rand", seed=3, **({} if heads is None else {"heads": heads}))])[0]
        (row, P, fn), = eng._state_writes(cn, [(0, iv)])
        E = eng._entries_E(cn, 0, J, P)
        S0 = torch.randn(1, eng.H, cn[1].shape[-1], cn[2].shape[-1], generator=torch.Generator().manual_seed(0))
        S1 = fn(S0)
        R = S1 - S0 + E  # S1 = S0 - E + R
        hs = range(eng.H) if heads is None else heads
        for h in range(eng.H):
            if h in hs:
                assert abs(float(R[0, h].norm() - E[0, h].norm())) <= 1e-6 * float(E[0, h].norm())
            else:
                assert torch.equal(S1[0, h], S0[0, h])
        assert (R[0, hs[0]] - E[0, hs[0]]).abs().max() > 1e-4  # a different matrix, not E itself
        iv2 = eng._resolve_ivs(c, [siv(0, J, mode="rand", seed=4, **({} if heads is None else {"heads": heads}))])[0]
        assert (eng._state_writes(cn, [(0, iv2)])[0][2](S0) - S1).abs().max() > 1e-4  # the seed matters
    lp = lp_rows(eng, [[siv(1, J, mode="rand", seed=3)], [siv(1, J, mode="rand", seed=3)], [siv(1, J)]])
    assert torch.equal(lp[0], lp[1]) and (lp[0][10:] - lp[2][10:]).abs().max() > 1e-6


def test_removing_the_whole_prefix_equals_zeroing_the_state(eng):
    P = 12
    for l in range(eng.L):
        o = o_rows(eng, [[siv(l, {"range": [0, P]}, at=P)], [], []], l, writes={l: [(1, P, lambda S: torch.zeros_like(S))]})
        assert (o[0, P:] - o[1, P:]).norm() <= 1e-6 * o[2, P:].norm() and o[1, P:].norm() > 1e-4  # relative to the unedited reads (S - E cancels to ~1e-7 |S|)
        assert (o[0, P] - o[1, P]).norm() <= 1e-6 * o[2, P].norm() and (o[2, P] - o[1, P]).norm() > 1e-3 * o[2, P].norm()


def test_rows_with_different_at_give_each_rows_solo_result(eng):
    J = [5, 6]
    ivs = [[siv(1, J, at=7)], [siv(1, J, at=11)], [siv(0, J, at=9), siv(1, [14], at=15)], []]
    c = eng.ctx["r_dst"]
    m = eng._metric(c, None)
    sets = [eng._resolve_ivs(c, i) for i in ivs]
    both = eng._eval_metric(c, m, sets, batch=8)  # one batch; the log-probs themselves move ~1e-5 with the batch shape on CPU (clean row too)
    for i, s in enumerate(sets):
        assert abs(both[i] - eng._eval_metric(c, m, [s])[0]) <= 1e-5
    assert abs(both[0] - both[3]) > 1e-4 or abs(both[1] - both[3]) > 1e-4 or abs(both[2] - both[3]) > 1e-4


def test_conv_tap_none_reproduces_the_captured_argument(eng):
    delta_only(eng)
    ids = eng.ctx["r_dst"]["ids"]
    T = len(ids)
    for l in range(eng.L):
        cap = eng._state_capture(ids, [l])[0][l]
        x = cap["x"].to(eng.device, eng.hf.dtype)
        pos = torch.arange(T, device=eng.device)[None]
        for arg in "qkv":
            got = eng._conv_arg(l, arg, None, x, pos)[0].cpu()
            assert (got - cap[arg][0]).norm() <= 1e-6 * cap[arg][0].norm(), (l, arg)
    c = eng.ctx["r_dst"]
    for inp in ("live", "clean"):
        iv = {"kind": "conv_tap", "layer": 1, "arg": "k", "tap": None, "pos": "all", "input": inp}
        lp = lp_rows(eng, [[], [iv]])
        assert (lp[0] - lp[1]).abs().max() <= 1e-5


def test_conv_tap_matches_an_independent_conv_with_the_weight_zeroed(eng):
    delta_only(eng)
    if not hasattr(eng.arch.mixer[1], "conv1d"):
        pytest.skip("the joint-conv layout of HF Qwen3-Next (fla: tests/test_lab_state_ops_fla.py compares with keys_with_tap_zeroed)")
    ids = eng.ctx["r_dst"]["ids"]
    l = 1
    cap = eng._state_capture(ids, [l])[0][l]
    m = eng.arch.mixer[l]
    x = cap["x"].to(eng.device, eng.hf.dtype)
    q, k, v, *_ = m.fix_query_key_value_ordering(m.in_proj_qkvz(x), m.in_proj_ba(x))
    pre = torch.cat([t.reshape(1, len(ids), -1) for t in (q, k, v)], -1).transpose(1, 2).float()  # [1, C, T]
    for tap in (-3, -2, -1, 0):
        W = m.conv1d.weight.detach().clone().float()
        W[:, 0, 3 + tap] = 0
        y = torch.nn.functional.silu(torch.nn.functional.conv1d(pre, W, groups=W.shape[0], padding=3)[..., : len(ids)]).transpose(1, 2)
        kd = m.key_dim
        want = y[..., kd: 2 * kd].reshape(1, len(ids), -1, m.head_k_dim)
        got = eng._conv_arg(l, "k", tap, x, torch.arange(len(ids), device=eng.device)[None])
        assert (got - want).abs().max() <= 1e-5, tap
    # in the engine: a tap -3 override on one position changes only reads from that position on
    iv = {"kind": "conv_tap", "layer": l, "arg": "k", "tap": -3, "pos": [20], "input": "live"}
    lp = lp_rows(eng, [[], [iv]])
    assert (lp[0][:20] - lp[1][:20]).abs().max() <= tol(eng, 0.0, 1e-5) and (lp[0][20:] - lp[1][20:]).abs().max() > 1e-5


def test_conv_tap_live_equals_clean_without_upstream_edits(eng):
    delta_only(eng)
    a = {"kind": "conv_tap", "layer": 1, "arg": "q", "tap": -2, "pos": [19, 22], "input": "live"}
    lp = lp_rows(eng, [[a], [{**a, "input": "clean"}]])
    assert (lp[0] - lp[1]).abs().max() <= 1e-5 and (lp[0][19:] - lp_rows(eng, [[]])[0][19:]).abs().max() > 1e-6


def test_state_sweep_shapes_and_prefix_reuse(eng):
    for entries in ([21, 22], "a"):  # reuse on from position 21; from 3 (< 16) the whole rows run
        kw = {"entries": entries}
        on = eng.op_state_sweep("r_dst", per_head=True, **kw)
        on_l = eng.op_state_sweep("r_dst", **kw)
        on_s = eng.op_state_sweep("r_dst", sets={"all": [0, 1], "first": [0]}, **kw)
        eng.prefix_reuse = False
        try:
            off = eng.op_state_sweep("r_dst", per_head=True, **kw)
            off_l = eng.op_state_sweep("r_dst", **kw)
            off_s = eng.op_state_sweep("r_dst", sets={"all": [0, 1], "first": [0]}, **kw)
        finally:
            eng.prefix_reuse = True
        a, b = np.load(on["array"]), np.load(off["array"])
        assert a.shape == (eng.L, eng.H) and np.isfinite(a).all() and np.abs(a).max() > 1e-5
        assert np.abs(a - b).max() <= 1e-5 and np.abs(np.load(on_l["array"]) - np.load(off_l["array"])).max() <= 1e-5
        assert all(abs(on_s["sets"][k] - off_s["sets"][k]) <= 1e-5 for k in on_s["sets"])
        assert on["prefix_reuse"] is (entries == [21, 22]) and off["prefix_reuse"] is False
        assert abs(on_s["sets"]["first"] - on_l["change"][0]) <= 1e-5
        assert on_l["do_t_rel_err"] <= 1e-5 and on_l["mode"] == "remove"


def test_state_sweep_groups_rand_and_server_path(eng):
    r = eng.op_state_sweep("r_dst", {"groups": [[19, 20], [21, 22]]}, layers=[0])
    both = eng.op_state_sweep("r_dst", [19, 20, 21, 22], layers=[0])
    assert r["do_t_rel_err"] <= 1e-5 and both["do_t_rel_err"] <= 1e-5  # two groups removed one after the other = the union at the end of the last
    rr = eng.op_state_sweep("r_dst", [5, 6], mode="rand", seed=1)
    assert rr["do_t_rel_err"] is None and len(rr["change"]) == eng.L
    out = eng.call("state_sweep", {"ctx": "r_dst", "entries": "a", "layers": [1]})
    assert out["layers"] == [1]


@pytest.mark.parametrize("inp", ["clean", "live"])
def test_conv_sweep_table_and_prefix_reuse(eng, inp):
    delta_only(eng)
    on = eng.op_conv_sweep("r_dst", arg="k", input=inp)
    eng.prefix_reuse = False
    try:
        off = eng.op_conv_sweep("r_dst", arg="k", input=inp)
    finally:
        eng.prefix_reuse = True
    a, b = np.load(on["array"]), np.load(off["array"])
    assert a.shape == (eng.L, 4) and np.isfinite(a).all() and np.abs(a).max() > 1e-6
    assert np.abs(a - b).max() <= 1e-5 and on["tap_none_max_abs"] <= 1e-5 and on["prefix_reuse"] is True and off["prefix_reuse"] is False
    assert set(on["table"]) == {"-3", "-2", "-1", "0"}


def test_state_ivs_and_state_attn_refused_off_delta_layers(tmp_path):
    from interpctl.engine import Engine, LabError

    try:
        e = Engine("mock-mamba2", device="cpu", workdir=str(tmp_path))
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")
    init_toy(e)
    for call in (lambda: e.op_state_sweep("r_dst", "a"), lambda: e.op_conv_sweep("r_dst")):  # state_attn / attn / head_sources: tests/test_lab_mamba2_state.py
        with pytest.raises(LabError, match="not available for hf_mamba2"):
            call()
    with pytest.raises(LabError, match="not available for hf_mamba2"):
        e._resolve_ivs(e.ctx["r_dst"], [siv(0, "a")])


def test_resolver_errors(eng):
    from interpctl.engine import LabError

    c = eng.ctx["r_dst"]
    for iv, msg in [(siv(5, "a"), "out of range"), (siv(0, "a", mode="zap"), "mode"), (siv(0, "a", heads=[9]), "head out of range"),
                    ({"kind": "conv_tap", "layer": 0, "arg": "z"}, "arg (must be|'k')"), ({"kind": "conv_tap", "layer": 0, "arg": "k", "tap": -4}, "tap must be|RWKV-7"),
                    ({"kind": "conv_tap", "layer": 0, "arg": "k", "tap": 1}, "tap must be|RWKV-7"), ({"kind": "conv_tap", "layer": 0, "input": "x"}, "input"),
                    ({"kind": "conv_tap", "layer": 0, "heads": [7]}, "head out of range")]:
        with pytest.raises(LabError, match=msg):
            eng._resolve_ivs(c, [iv])
