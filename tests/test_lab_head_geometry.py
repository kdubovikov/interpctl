"""On the CPU mocks: Mamba2 in the state ops (state_attn / attn / head statistics
through the canonical diagonal form, kernel ivs on C_t = q, B = k, x = v, o), the query-geometry columns of head_stats
(gamma_obs, load_mean, S_obs, tilt; parity with interpctl.recurrent.w7law.head_bounds), the batched head_stats op (one forward
per batch of contexts, keys and q for every head of a layer set), device-agnostic effective keys and state_attn ivs=."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from interpctl.recurrent import w7law as W7  # noqa: E402
from interpctl.recurrent import xarch  # noqa: E402

from interpctl.ops_state import HEAD_STATS, arch_ia, eff_keys, eff_keys_rows, head_stats, query_geometry  # noqa: E402

from .test_lab_linear import init_toy  # noqa: E402

ENT = [4, 7, 10, 13, 16]


def _engine(name, tmp):
    from interpctl.engine import Engine

    try:
        e = Engine(name, device="cpu", workdir=str(tmp))
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")
    init_toy(e)
    with torch.no_grad():  # long memory and a loud mixer output (as tests/test_lab_state_ops.py)
        for m in e.arch.mixer:
            m.A_log.fill_(-3.0)
            m.out_proj.weight.mul_(4.0)
    e.cache.clear()
    return e


@pytest.fixture(scope="module")
def mb(tmp_path_factory):
    return _engine("mock-mamba2", tmp_path_factory.mktemp("w8_mamba2"))


@pytest.fixture(scope="module", params=["mock-linear", "mock-mamba2"])
def eng(request, tmp_path_factory):
    return _engine(request.param, tmp_path_factory.mktemp("w8_" + request.param))


def canon(e, name, l, ivs=None):
    cap = e._state_capture(e.ctx[name]["ids"], [l], ivs=ivs)[0][l]
    return cap, e._canon_layer(l, cap)


def stat(name, l=1, h=1, entries=ENT, queried=2, **kw):
    return {"stat": name, "layer": l, "head": h, "entries": list(entries), "queried": queried, **kw}


def qiv(l, pos, **kw):
    return {"kind": "kernel", "arg": "q", "layer": l, "pos": pos, **kw}


def lp(e, rows_ivs):
    c = e.ctx["r_dst"]
    ids = c["ids"]
    riv = [e._resolve_ivs(c, ivs) for ivs in rows_ivs]
    return e._forward([ids] * len(riv), riv, lp_pos=[list(range(len(ids)))] * len(riv))[0]


# ---------------------------------------------------------------------------------------------------- Mamba2: canonical form
def test_mamba2_canonical_form_matches_the_study_replay(mb):
    """The dispatcher's capture -> ssd_canon equals z9hooks.mamba_canon on mamba2.hooked's capture of the same forward, and
    sum_j a v + D x reproduces the scan output (chunked: T = 24 > chunk 16)."""
    MB = pytest.importorskip("mamba2", reason="study module not vendored")
    Z9 = pytest.importorskip("z9hooks", reason="study module not vendored")

    ids = torch.tensor([mb.ctx["r_dst"]["ids"]])
    t = ids.shape[1] - 1
    with MB.hooked(mb.hf, capture={0, 1}) as got:
        mb.hf(input_ids=ids, use_cache=False)
    for l in (0, 1):
        ref, err = Z9.mamba_canon(got[l], t)
        assert err <= 1e-5
        _, cn = canon(mb, "r_dst", l)
        for a, b in zip(cn, ref):
            assert (a - b).abs().max() <= 1e-6 * max(1.0, float(b.abs().max()))


def test_mamba2_clean_forward_is_bit_identical_through_the_dispatcher(mb):
    ids = torch.tensor([mb.ctx["r_dst"]["ids"]])
    on = mb.hf(input_ids=ids, use_cache=False).logits
    mb._remove_kernels()
    try:
        off = mb.hf(input_ids=ids, use_cache=False).logits
    finally:
        mb._install_kernels()
    assert torch.equal(on, off)


def test_mamba2_state_attn_reconstructs_and_dla_sums(mb):
    dla = np.load(mb.op_dla("r_dst")["array"])
    for l in range(mb.L):
        r = mb.op_state_attn("r_dst", l, "all", entries=ENT, queried=2)
        assert r["totals"]["recon_rel_err"] <= 1e-5, r["totals"]
        assert r["selectors"]["n"] == 1 and r["selectors"]["heads_per_selector"] == mb.H
        for h, p in enumerate(r["per_head"]):
            assert abs(p["dla_sum"] - p["dla_actual"]) <= 1e-5 * max(1.0, abs(p["dla_actual"])), (l, h, p)
            assert abs(p["dla_actual"] - dla[l, h]) <= 1e-4 * max(1.0, abs(dla[l, h]))
            assert set(HEAD_STATS) <= set(p)
        q = np.load(r["array_q"])
        assert np.abs(q - q[:1]).max() == 0  # ngroups = 1: every head reads with the same C_t
    one = mb.op_state_attn("r_dst", 1, 2, top=24)
    cap, cn = canon(mb, "r_dst", 1)
    a = arch_ia(cn, 23)[0][2]
    tok = {x["pos"]: x for x in one["tokens"]}
    assert all(abs(tok[s]["a"] - float(a[s])) <= 1e-6 for s in tok)
    assert all(abs(tok[s]["beta"] - float(cap["dt"][0, s, 2])) <= 1e-6 for s in tok)  # the write strength column is Δ
    assert abs(one["totals"]["bonus_dla"]) > 0  # D x_t is booked to the query token
    att = mb.op_attn("r_dst")
    assert att["kind"] == "implicit" and np.load(att["array"]).shape[:2] == (mb.L, mb.H)
    assert mb.op_head_sources("r_dst", 0, 1)["kind"] == "implicit"


# ---------------------------------------------------------------------------------------------------- Mamba2: kernel ivs
def test_mamba2_kernel_q_iv_is_a_read_only_override(mb):
    l, t = 1, 20
    c = mb.ctx["r_dst"]
    src_q = mb._cached("r_src", "k:q", l)[[t]]  # [1, ngroups, N]
    assert src_q.shape == (1, 1, 16)
    out = lp(mb, [[], [qiv(l, [t], src="r_src")], [qiv(l, [t], value=src_q.tolist())], [qiv(l, [t], heads=[0], src="r_src")],
                  [qiv(l, [t], src="r_dst")]])
    assert (out[1][:t] - out[0][:t]).abs().max() == 0  # a q override at t changes nothing before t ...
    assert (out[1][t] - out[0][t]).abs().max() > 1e-4  # ... and the read at t
    assert torch.equal(out[1], out[2]) and torch.equal(out[1], out[3])
    assert (out[4] - out[0]).abs().max() <= 1e-5  # own clean value: identity
    from interpctl.engine import LabError

    with pytest.raises(LabError, match="head out of range"):
        mb._resolve_ivs(c, [qiv(l, [t], heads=[1], src="r_src")])  # q has ngroups (1) heads
    with pytest.raises(LabError, match="kernel arg"):
        mb._resolve_ivs(c, [{"kind": "kernel", "arg": "beta", "layer": l, "pos": [t], "zero": True}])
    for arg in ("k", "v", "o"):  # B / x change the writes at t (and every later read), o the head output at t
        o2 = lp(mb, [[], [{"kind": "kernel", "arg": arg, "layer": 0, "pos": [t], "zero": True}]])
        assert (o2[1][:t] - o2[0][:t]).abs().max() == 0 and (o2[1][t] - o2[0][t]).abs().max() > 1e-5, arg
    ks = mb.op_kernel_sweep("r_src", "r_dst", arg="q", layers=[0, 1])
    assert len(ks["recovery"]) == 2 and all(np.isfinite(ks["recovery"]))


def test_mamba2_head_stat_metric_under_a_query_swap(mb):
    """E2's operation: B's state read with A's C_t, scored as a head statistic; equals head_stats on B's canonical layer
    with q_t replaced by A's (the queries enter nowhere else)."""
    l, h, t = 1, 2, 23
    c = mb.ctx["r_dst"]
    swap = mb._resolve_ivs(c, [qiv(l, [t], src="r_src")])
    _, cn = canon(mb, "r_dst", l)
    _, cs = canon(mb, "r_src", l)
    q = cn[0].clone()
    q[:, :, t] = cs[0][:, :, t]
    cx = (q, *cn[1:])
    for name in ("share", "gamma_obs", "load_mean", "tilt"):
        got = mb._eval_metric(c, stat(name, l=l, h=h), [[], swap])
        assert got[0] == pytest.approx(float(head_stats(cn, t, [[p] for p in ENT], 2)[0][name][h]), abs=1e-5, nan_ok=True)
        assert got[1] == pytest.approx(float(head_stats(cx, t, [[p] for p in ENT], 2)[0][name][h]), abs=1e-5, nan_ok=True)


# ---------------------------------------------------------------------------------------------------- effective keys
def test_eff_keys_rows_match_the_loop_per_row(eng):
    """Batched rows with different read positions = the single-row carry; Mamba2's closed form = the step-by-step carry."""
    _, cn = canon(eng, "r_dst", 1)
    _, cs = canon(eng, "r_src", 1)
    cb = tuple(torch.cat([a, b]) for a, b in zip(cn, cs))
    t, pos = [23, 18], [[4, 10, 16], [2, 9, 18]]
    K = eff_keys_rows(cb, t, pos)
    for n in range(2):
        q, k, v, d, u, w = (x[n] for x in cb)
        ref = []
        for p in pos[n]:
            x = k[:, p]
            for i in range(p + 1, t[n] + 1):
                x = d[:, i] * x + u[:, i] * (x * w[:, i]).sum(-1, keepdim=True)
            ref.append(x)
        ref = torch.stack(ref, 1)
        assert (K[n] - ref).abs().max() <= 1e-5 * ref.abs().max()
        assert torch.allclose(eff_keys(tuple(x[n: n + 1] for x in cb), t[n], pos[n]), K[n])
    a = arch_ia(cn, 23)[0][:, [4, 10, 16]]
    assert (torch.einsum("hpd,hd->hp", K[0], cn[0][0][:, 23]) - a).abs().max() <= 1e-5 * a.abs().max()


# ---------------------------------------------------------------------------------------------------- query geometry
def test_query_geometry_equals_w7law_head_bounds(eng):
    """gamma_obs / S_obs from head_stats are w7law.head_bounds' on the same keys (W7law's capture computed them that way);
    tilt and load_mean follow their definitions in the span coordinates."""
    for l in range(eng.L):
        _, cn = canon(eng, "r_dst", l)
        st, Kt, pos = head_stats(cn, 23, [[p] for p in ENT], 2)
        H = Kt.shape[0]
        qi = torch.full((H,), 2)
        kq_raw = cn[1][0][:, 10].norm(dim=-1)
        b = W7.head_bounds(Kt.double(), cn[0][0][:, 23].double(), qi, kq_raw_norm=kq_raw.double())
        for name, ref in (("gamma_obs", "gamma_obs"), ("S_obs", "S_obs"), ("or_share", "or_share"), ("share", "share_obs"), ("rho", "rho")):
            assert torch.allclose(st[name].double(), b[ref], atol=2e-5, equal_nan=True), (l, name, st[name], b[ref])
        tau = (b["share_obs"] - b["or_share"]) / (b["S_obs"] - b["or_share"])
        ok = (b["S_obs"] - b["or_share"]) > 1e-6
        assert torch.allclose(st["tilt"].double()[ok], tau[ok], atol=1e-4)
        assert (st["share"] <= st["S_obs"] + 1e-5).all()  # the realised query is feasible at its own alignment


def test_query_geometry_on_constructed_queries():
    """Matched filter: gamma 1, load 0, share = or_share; zero-forcing: share 1 = S_obs (tilt 1); u + lam * kbar_perp:
    load_mean = lam (1 - (kbar . u)^2); an erased queried key: NaN."""
    g = torch.Generator().manual_seed(0)
    G, dk, qi = 6, 10, 2
    K = torch.randn(1, 1, G, dk, generator=g) + 0.8 * torch.randn(dk, generator=g)  # a shared component
    u = K[0, 0, qi] / K[0, 0, qi].norm()
    oth = torch.cat([K[0, 0, :qi], K[0, 0, qi + 1:]])
    kbar = oth.sum(0) / oth.sum(0).norm()
    kp = kbar - (kbar @ u) * u
    Q, _ = torch.linalg.qr(oth.T)
    zf = u - Q @ (Q.T @ u)
    k0 = K[0, 0, qi].norm()[None, None]
    for q, want in ((u, {"gamma_obs": 1.0, "load_mean": 0.0}), (zf, {"tilt": 1.0, "S_obs": 1.0}),
                    (u + 0.7 * kp, {"load_mean": 0.7 * (1 - float(kbar @ u) ** 2)}), (3 * u - 0.4 * kp, {"load_mean": -0.4 / 3 * (1 - float(kbar @ u) ** 2)})):
        r = query_geometry(K, q[None, None], [qi], k0, bounds=True)
        for n, v in want.items():
            assert float(r[n]) == pytest.approx(v, abs=1e-4), (n, float(r[n]), v)
    r = query_geometry(K, u[None, None], [qi], k0 * 1e9, bounds=True)
    assert all(torch.isnan(x).all() for x in r.values())


# ---------------------------------------------------------------------------------------------------- the batched op
def _ctxs(e, n=5):
    names = []
    for i in range(n):  # different lengths: right padding inside one batch
        T = 24 - (i % 3)
        ids = torch.randint(5, len(e.tok) - 5, (T,), generator=torch.Generator().manual_seed(100 + i)).tolist()
        nm = f"w8_{i}"
        e.ctx[nm] = {"name": nm, "ids": ids, "text": "", "spans": {f"e{j}": [p, p + 1] for j, p in enumerate(ENT)},
                     "metric": {"suffix": "", "a": " yes", "b": " no"}}
        names.append(nm)
    return names


def test_head_stats_op_equals_state_attn_per_context(eng):
    names = _ctxs(eng)
    ent = [f"e{j}" for j in range(len(ENT))]
    qis = [0, 1, 2, 3, 4]
    r = eng.op_head_stats(names, entries=ent, queried=qis, batch=2)  # 3 batches, mixed lengths
    z = np.load(r["array"])
    K, Q = np.load(r["array_keys"]), np.load(r["array_q"])
    assert z["share"].shape == (5, eng.L, eng.H) and K.shape[:4] == (5, eng.L, eng.H, len(ENT)) and Q.shape[:3] == (5, eng.L, eng.H)
    assert r["recon_rel_err_max"] <= 1e-5 and list(z["t"]) == [len(eng.ctx[n]["ids"]) - 1 for n in names]
    assert ("selectors" in r) == (eng.arch.kind[0] == "ssd")
    for i, n in enumerate(names):
        for l in range(eng.L):
            sa = eng.op_state_attn(n, l, "all", entries=ent, queried=qis[i])
            for h, p in enumerate(sa["per_head"]):
                for s in HEAD_STATS:
                    assert z[s][i, l, h] == pytest.approx(p[s], rel=1e-4, abs=2e-5, nan_ok=True), (n, l, h, s)
            Ks = np.load(sa["array_keys"])  # sorted positions == group order here
            assert np.abs(K[i, l] - Ks).max() <= 1e-5 * max(1.0, np.abs(Ks).max())
            assert np.abs(Q[i, l] - np.load(sa["array_q"])).max() <= 1e-6
    one = eng.op_head_stats(names[0], layers=[1], entries=ent, queried=1, keys=False, bounds=False, recon=False)
    assert "array_keys" not in one and np.load(one["array"])["share"].shape == (1, 1, eng.H)
    assert "S_obs" not in np.load(one["array"])
    from interpctl.engine import LabError

    eng.ctx["w8_bad"] = {**eng.ctx[names[0]], "name": "w8_bad", "spans": {**eng.ctx[names[0]]["spans"], "e0": [3, 5]}}
    for kw, msg in (({"ctxs": [names[0], "w8_bad"]}, "same sizes"), ({"ctxs": names, "queried": [0, 1]}, "one per context"),
                    ({"ctxs": names, "query": [20, 23]}, "one position")):
        with pytest.raises(LabError, match=msg):
            eng.op_head_stats(**{"entries": ent, "queried": 0, **kw})


def test_head_stats_op_under_ivs_and_state_attn_ivs(eng):
    """ivs= on the batched op and on state_attn: the same numbers as the head-statistic metric under that iv."""
    names = _ctxs(eng, 2)
    ent = [f"e{j}" for j in range(len(ENT))]
    l, h, t = 1, 1, 23
    iv = qiv(l, [t], src="r_src")
    r = eng.op_head_stats(names[:1], layers=[l], entries=ent, queried=2, ivs=[iv])
    z = np.load(r["array"])
    c = eng.ctx[names[0]]
    sa = eng.op_state_attn(names[0], l, "all", entries=ent, queried=2, ivs=[iv])
    clean = eng.op_state_attn(names[0], l, "all", entries=ent, queried=2)
    for s in ("share", "gamma_obs", "tilt"):
        m = eng._eval_metric(c, stat(s, l=l, h=h, entries=ent), [eng._resolve_ivs(c, [iv])])[0]
        assert m == pytest.approx(sa["per_head"][h][s], abs=1e-5, nan_ok=True)
        assert m == pytest.approx(float(z[s][0, 0, h]), abs=1e-5, nan_ok=True)
    assert sa["ivs"] == 1 and abs(sa["per_head"][h]["share"] - clean["per_head"][h]["share"]) > 1e-6


# ---------------------------------------------------------------------------------------------------- load check
def test_load_refuses_unloaded_checkpoint_keys(tmp_path, monkeypatch):
    """arch.load (fla families, HF Mamba2) refuses a checkpoint whose keys do not all land (W7law's GLA g_norm), reports a
    clean load in `info`, and LAB_ALLOW_UNLOADED lets checked keys through."""
    from safetensors.torch import load_file, save_file
    from transformers import Mamba2Config, Mamba2ForCausalLM

    from interpctl import arch

    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(arch_tok())
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")
    m = Mamba2ForCausalLM(Mamba2Config(vocab_size=len(tok), hidden_size=64, num_hidden_layers=2, num_heads=4, head_dim=32, expand=2,
                                       state_size=16, n_groups=1, chunk_size=16))
    good, bad = tmp_path / "good", tmp_path / "bad"
    for d in (good, bad):
        m.save_pretrained(d)
        tok.save_pretrained(d)
    f = bad / "model.safetensors"
    sd = load_file(f)
    sd["backbone.layers.0.mixer.norm.weight_swish_gate"] = sd.pop("backbone.layers.0.mixer.norm.weight")
    save_file(sd, f, metadata={"format": "pt"})
    _, hf = arch.load(str(good), torch.float32)
    assert hf.lab_load_info["unmatched"] == 0
    with pytest.raises(arch.UnloadedKeys, match="norm.weight"):
        arch.load(str(bad), torch.float32)
    monkeypatch.setenv("LAB_ALLOW_UNLOADED", r"layers\.0\.mixer\.norm\.weight")
    _, hf = arch.load(str(bad), torch.float32)
    assert hf.lab_load_info["unmatched"] == 2 and hf.lab_load_info["allowed"]
    assert arch.LOAD_RENAMES["gla"] == {r"g_norm_swish_gate": "g_norm"} and arch.FLA_TYPES["gla"] == "fla_gla"


def arch_tok():
    from interpctl._util import MOCK_TOKENIZER

    return MOCK_TOKENIZER
