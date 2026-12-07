"""Hybrids (softmax and linear layers in one model) on the CPU mock `mock-hybrid`
(HF Qwen3.5: linear / full / linear; 4 x 16 linear value heads over 2 key heads (num_v_heads > num_heads), 2 x 32 gated
softmax heads over 1 KV head). Linear layers keep the state ops; softmax layers run kvmask.attend behind the dispatcher
(kernel ivs, key masks, k:p), as the fla transformer does."""

import numpy as np
import pytest
import torch

from .test_lab_linear import init_toy

ENT = [4, 7, 10, 13, 16]
SOFT, LIN = 1, 2  # layer indices of the mock


@pytest.fixture(scope="module")
def eng(tmp_path_factory):
    from interpctl.engine import Engine

    try:
        e = Engine("mock-hybrid", device="cpu", workdir=str(tmp_path_factory.mktemp("w10")))
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")
    init_toy(e)
    with torch.no_grad():
        for m in e.arch.mixer:
            if hasattr(m, "A_log"):
                m.A_log.fill_(-3.0)
    e.cache.clear()
    for n, seed in (("a", 11), ("b", 12)):
        ids = torch.randint(5, len(e.tok) - 5, (24,), generator=torch.Generator().manual_seed(seed)).tolist()
        e.op_ctx_add(n, ids=ids, spans={f"e{j}": [p, p + 1] for j, p in enumerate(ENT)})
        e.ctx[n]["metric"] = {"suffix": "", "a": " yes", "b": " no"}
    return e


def share_metric(l, h, queried=2):
    return {"stat": "share", "layer": l, "head": h, "entries": [f"e{j}" for j in range(len(ENT))], "queried": queried}


def test_loads_with_per_layer_heads(eng):
    i = eng.op_info()
    assert i["layer_kinds"] == ["delta", "softmax", "delta"]
    assert i["heads_per_layer"] == [[4, 16], [2, 32], [4, 16]] and i["kv_heads_per_layer"] == [4, 1, 4]
    assert eng.H == 4 and not eng.arch.flags.prefix_cache and eng.hf.config._attn_implementation == "lab_kv"
    _, got = eng._forward([eng.ctx["a"]["ids"]], [[]], capture={"head": [0, 1, 2]})
    assert tuple(got["head"][SOFT].shape[2:]) == (2, 32) and tuple(got["head"][LIN].shape[2:]) == (4, 16)


def test_logits_match_plain_hf_attention(eng):
    """The lab's forward (softmax layers through kvmask.attend and the dispatcher) = the model with HF's SDPA, no lab hooks."""
    ids = eng.ctx["a"]["ids"]
    lp, _ = eng._forward([ids], [[]], lp_pos=[list(range(len(ids)))])
    eng._remove_kernels()
    eng.hf.set_attn_implementation("sdpa")
    try:
        ref = torch.log_softmax(eng.hf(input_ids=torch.tensor([ids])).logits[0].float(), -1)
    finally:
        eng.hf.set_attn_implementation("lab_kv")
        eng._install_kernels()
    assert (lp[0] - ref).abs().max() <= 2e-5


def test_softmax_head_sources_sum_a_v_is_the_head_output(eng):
    """Σ_s p_{t,s} (v_s ⊙ σ(gate_t)) W_O,h = the head's o_proj contribution (softmax layer, gated); per-source DLA sums."""
    for h in range(2):
        r = eng.op_head_sources("a", SOFT, h, metric={"suffix": "", "a": eng.tok.decode([5]), "b": eng.tok.decode([6])})
        assert r["totals"]["z_rel_err"] <= 1e-5 and r["totals"]["contrib_rel_err"] <= 1e-5
        assert r["totals"]["dla"] == pytest.approx(r["totals"]["dla_actual"], abs=1e-5)
    from interpctl.engine import LabError

    with pytest.raises(LabError, match="head in"):
        eng.op_head_sources("a", SOFT, 2)


def test_linear_state_attn_recon_on_hybrid(eng):
    """Σ_j a_{t,j} v_j = o_t on the linear layers (grouped value heads)."""
    for l in (0, LIN):
        r = eng.op_state_attn("a", l, "all")
        assert r["totals"]["recon_rel_err"] <= 1e-5 and r["totals"]["dla_err_max"] <= 1e-5


def test_softmax_head_patch_identity(eng):
    """A softmax head's output patch: own value = exactly clean; the src value = removing dst's head output and adding src's
    (the head's residual write is linear in z: zero + patch-with-difference agree with the patch)."""
    c = eng.ctx["b"]
    m = eng._metric(c, None)
    clean = eng._eval_metric(c, m, [[]])[0]
    own = eng._eval_metric(c, m, [eng._resolve_ivs(c, [{"kind": "patch", "site": "head", "layer": SOFT, "head": 1, "pos": "all", "src": "b"}])])[0]
    assert own == clean
    rec = eng.op_head_sweep("a", "b", pos="all", layers=[SOFT])
    assert rec["array"] and np.load(rec["array"]).shape == (1, eng.H) and np.isnan(np.load(rec["array"])[0, 2:]).all()
    zb, za = eng._cached("b", "head", SOFT), eng._cached("a", "head", SOFT)
    W = eng._oproj(SOFT).weight.float().cpu()[:, 32:64]
    resid_delta = (za[:, 1] - zb[:, 1]) @ W.T  # what the patch adds to the mixer's output (the residual write), per position
    lay = eng._mix(SOFT)

    def add(mod, args, out):
        h = out[0] if isinstance(out, tuple) else out
        h += resid_delta[None].to(h.dtype)
        return out
    hk = lay.register_forward_hook(add)
    try:
        lp, _ = eng._forward([c["ids"]], [[]])
    finally:
        hk.remove()
    lp2, _ = eng._forward([c["ids"]], [eng._resolve_ivs(c, [{"kind": "patch", "site": "head", "layer": SOFT, "head": 1, "pos": "all", "src": "a"}])])
    assert (lp[0] - lp2[0]).abs().max() <= 1e-5


def test_softmax_head_stats_equal_metric_and_p(eng):
    names = ["a", "b"]
    r = eng.op_head_stats(names, layers=[SOFT], entries=[f"e{j}" for j in range(len(ENT))], queried=[2, 3])
    z = np.load(r["array"])
    assert r["kind"] == "softmax" and z["share"].shape == (2, 1, 2)
    _, got = eng._forward([eng.ctx["a"]["ids"]], [[]], capture={"k:p": [SOFT]})
    p = got["k:p"][SOFT][0][:, -1]  # [H, T]
    A = p[:, ENT]
    assert np.allclose(z["share"][0, 0], (A[:, 2] / A.sum(-1)).numpy(), atol=1e-6)
    assert np.allclose(z["mass"][0, 0], A.sum(-1).numpy(), atol=1e-6)
    for i, n in enumerate(names):
        for h in range(2):
            v = eng._eval_metric(eng.ctx[n], share_metric(SOFT, h, [2, 3][i]), [[]])[0]
            assert v == pytest.approx(float(z["share"][i, 0, h]), abs=1e-5)
    lin = eng.op_head_stats(names, layers=[0, LIN], entries=[f"e{j}" for j in range(len(ENT))], queried=2, bounds=False)
    assert lin["recon_rel_err_max"] <= 1e-5 and np.load(lin["array"])["share"].shape == (2, 2, 4)


def test_softmax_kernel_and_key_mask_ivs(eng):
    """Kernel q iv (own value = clean, exactly; src value moves the share) and a key mask on the softmax layer."""
    c = eng.ctx["b"]
    m = share_metric(SOFT, 0)
    clean = eng._eval_metric(c, m, [[]])[0]
    q_own = {"kind": "kernel", "arg": "q", "layer": SOFT, "pos": "decision", "heads": [0], "src": "b"}
    q_src = dict(q_own, src="a")
    k_one = {"kind": "kernel", "arg": "k", "layer": SOFT, "pos": "all", "heads": [0], "src": "b"}  # k has 1 KV head
    v_own, v_src, v_k = eng._eval_metric(c, m, [eng._resolve_ivs(c, [x]) for x in (q_own, q_src, k_one)])
    assert v_own == clean and v_k == clean and abs(v_src - clean) > 1e-4
    from interpctl.engine import LabError

    with pytest.raises(LabError, match="head out of range"):
        eng._resolve_ivs(c, [dict(k_one, heads=[1])])
    others = [f"e{j}" for j in range(len(ENT)) if j != 2]
    masked = eng._eval_metric(c, m, [eng._resolve_ivs(c, [{"kind": "state", "layer": SOFT, "entries": others, "at": 0}])])[0]
    assert masked == pytest.approx(1.0, abs=1e-6)


def test_path_patch_q_k_receivers_on_gated_softmax_layer(eng):
    """A softmax head's p depends on its q and k only, so path patching into q / k receivers of every head of the softmax layer
    gives the same share as the mixer receiver (which also moves v and the gate): checks the gated q rows [q_h | gate_h]."""
    S = [[0, h] for h in range(4)] + [["mlp", 0]]
    m = share_metric(SOFT, 1)
    mix = eng.op_path_patch("a", "b", S, [["mixer", SOFT]], receiver_pos="all", kv_pos="all", metric=m)
    qk = eng.op_path_patch("a", "b", S, [[SOFT, h, "q"] for h in range(2)] + [[SOFT, 0, "k"]], receiver_pos="all", kv_pos="all", metric=m)
    assert abs(mix["effect"]) > 1e-4 and qk["m_patched"] == pytest.approx(mix["m_patched"], abs=1e-5)
    q_only = eng.op_path_patch("a", "b", S, [[SOFT, h, "q"] for h in range(2)], receiver_pos="all", kv_pos="all", metric=m)
    assert abs(q_only["m_patched"] - mix["m_patched"]) > 1e-5  # k carries part of it: the receivers are separable


def test_sweeps_cover_each_layers_heads(eng):
    r = eng.op_head_sweep("a", "b")
    arr = np.load(r["array"])
    assert arr.shape == (3, 4) and np.isnan(arr[SOFT, 2:]).all() and not np.isnan(arr[0]).any()
    s = eng.op_path_sweep("a", "b", [["mixer", LIN]], senders="heads_before", receiver_pos="all", kv_pos="all")
    assert s["n_senders"] == 4 + 2 and np.load(s["array"]).shape == (3, 5)
    k = eng.op_kernel_sweep("a", "b", arg="q", per_head=True)
    assert np.load(k["array"]).shape == (3, 4)
    a = eng.op_attn("a", layers=[SOFT], spans=["e0", "e1"])
    assert np.load(a["array"]).shape == (1, 4, 2)
    from interpctl.engine import LabError

    with pytest.raises(LabError, match="one layer kind"):
        eng.op_attn("a", layers=[0, SOFT])
    d = eng.op_dla("a", metric={"suffix": "", "a": eng.tok.decode([5]), "b": eng.tok.decode([6])})
    assert np.load(d["array"]).shape == (3, 4) and (np.load(d["array"])[SOFT, 2:] == 0).all()
