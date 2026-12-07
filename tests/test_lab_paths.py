"""Path patching on the random tiny Qwen3 (CPU, fp32): exactness identities."""

import numpy as np
import pytest
import torch

from interpctl._util import MOCK_MODEL
from ._ctx import two_by_two

TOL = 2e-4  # results are rounded to 4 decimals by Engine.call


@pytest.fixture(scope="module")
def eng(tmp_path_factory):
    pytest.importorskip("transformers")
    from interpctl.engine import Engine

    try:
        e = Engine(MOCK_MODEL, device="cpu", workdir=str(tmp_path_factory.mktemp("lab_paths")))
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")
    # the mock's default init (std 0.02) makes every logit ~equal, so identities would hold vacuously: re-init
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for p in e.hf.parameters():
            if p.ndim == 2:
                p.copy_(torch.randn(p.shape, generator=g) * (1.0 if p.shape[0] == len(e.tok) else 0.4))
    e.cache.clear()
    for n, seed in (("r_src", 2), ("r_dst", 3)):  # unrelated random token sequences: large src -> dst differences
        ids = torch.randint(5, len(e.tok) - 5, (20,), generator=torch.Generator().manual_seed(seed)).tolist()
        e.ctx[n] = {"name": n, "ids": ids, "text": "", "spans": {"obs": [3, 8]},
                    "metric": {"suffix": "", "a": " yes", "b": " no"}}
    two_by_two(e, "b")  # question baked in: 'decision' is the readout position
    two_by_two(e, "a", bake=False)
    return e


def pp(eng, **kw):
    kw.setdefault("src", "b_TT")
    kw.setdefault("dst", "b_FT")
    return eng.call("path_patch", kw)


def m_with_hooks(eng, dst, hooks):
    """Metric of dst with extra forward hooks {module: fn} installed (independent of the path-patching code)."""
    hs = [mod.register_forward_hook(fn) for mod, fn in hooks]
    try:
        c = eng.ctx[dst]
        return eng._eval_metric(c, eng._metric(c, None), [[]])[0]
    finally:
        for h in hs:
            h.remove()


def test_src_equals_dst_is_zero(eng):
    for S, R in [([[0, 1]], [[2, 0, "q"], [2, 1, "k"], [3, 3, "v"]]), ([["mlp", 1]], "logits"),
                 ([[0, 0], [1, 2], ["mlp", 0]], [[3, 1, "q"], "logits"])]:
        r = pp(eng, src="b_FT", dst="b_FT", senders=S, receivers=R)
        assert abs(r["effect"]) < TOL and r["recovery"] is None
    # with different src, same sender but sender_pos selecting nothing new: patching dst into dst on a span
    r = pp(eng, src="b_FT", dst="b_FT", senders=[[0, 1]], receivers=[[1, 0, "q"]], sender_pos="obs")
    assert abs(r["effect"]) < TOL


def test_last_layer_logits_equals_plain_patch(eng):
    L = eng.L - 1
    # last-layer MLP -> logits is the plain MLP patch (nothing is downstream of it)
    plain = eng.call("patch_sweep", {"src": "r_src", "dst": "r_dst", "site": "mlp", "layers": [L], "pos": ["decision"]})["recovery"][0][0]
    r = pp(eng, src="r_src", dst="r_dst", senders=[["mlp", L]], receivers="logits", sender_pos="decision")
    assert abs(r["effect"]) > 10 * TOL
    assert abs(r["recovery"] - plain) < 2e-3  # patch_sweep rounds to 3 decimals
    # last-layer head -> logits is the plain head patch with the last MLP frozen to its clean output (the head -> MLP
    # path is excluded by construction): reference = one run with a head patch from src and an MLP patch from dst
    for h in range(eng.H):
        ivs = [{"kind": "patch", "site": "head", "layer": L, "head": h, "pos": "decision", "src": "r_src"},
               {"kind": "patch", "site": "mlp", "layer": L, "pos": "decision", "src": "r_dst"}]
        want = eng.call("run", {"ctx": "r_dst", "ivs": ivs})["metric_intervened"]
        got = pp(eng, src="r_src", dst="r_dst", senders=[[L, h]], receivers="logits", sender_pos="decision")["m_patched"]
        assert abs(want - got) < TOL
    # sender_pos='all' is the same: a last-layer head only touches its own position's final residual
    a = pp(eng, src="r_src", dst="r_dst", senders=[[L, 2]], receivers="logits")["m_patched"]
    b = pp(eng, src="r_src", dst="r_dst", senders=[[L, 2]], receivers="logits", sender_pos="decision")["m_patched"]
    assert abs(a - b) < TOL
    # joint last-layer heads + MLP: the MLP is a sender too (patched from src), so it equals the plain joint patch
    ivs = [{"kind": "patch", "site": "head", "layer": L, "head": h, "pos": "decision", "src": "r_src"} for h in (0, 3)]
    ivs.append({"kind": "patch", "site": "mlp", "layer": L, "pos": "decision", "src": "r_src"})
    want = eng.call("run", {"ctx": "r_dst", "ivs": ivs})["metric_intervened"]
    got = pp(eng, src="r_src", dst="r_dst", senders=[[L, 0], [L, 3], ["mlp", L]], receivers="logits", sender_pos="decision")["m_patched"]
    assert abs(want - got) < TOL


def test_precedence_errors(eng):
    from interpctl.engine import LabError

    for S, R in [([[2, 0]], [[2, 1, "q"]]), ([[3, 0]], [[1, 0, "k"]]), ([["mlp", 2]], [[2, 0, "v"]]),
                 ([[1, 0]], [[3, 0, "q"], [1, 1, "q"]])]:
        with pytest.raises(LabError, match="before"):
            pp(eng, senders=S, receivers=R)
    pp(eng, senders=[["mlp", 1]], receivers=[[2, 0, "v"]])  # strictly earlier layer is fine
    with pytest.raises(LabError):
        pp(eng, senders=[[0, 9]], receivers="logits")
    with pytest.raises(LabError):
        pp(eng, senders=[[0, 0]], receivers=[[1, 0, "x"]])
    eng.call("dir_diffmeans", {"name": "ppd", "pos_ctxs": ["b_TT"], "neg_ctxs": ["b_FT"], "layer": 2})
    with pytest.raises(LabError, match="readout"):
        pp(eng, senders=[[0, 0]], receivers="logits", metric={"probe": "ppd", "layer": 2})


def reference(eng, dst, src, S, j, kind, idx, pos):
    """Receiver input (q_proj / k_proj / v_proj output slice) at layer j reconstructed from weights: with all other
    components frozen, the residual entering layer j is the clean one plus the senders' output deltas."""
    cd, cs = eng.ctx[dst], eng.ctx[src]
    x = eng._cached(dst, "resid", j - 1).clone() if j else None
    for site, l, h in S:
        if site == "head":
            Wo = eng.layers[l].self_attn.o_proj.weight.float()[:, h * eng.hd:(h + 1) * eng.hd]
            dz = eng._cached(src, "head", l)[:, h] - eng._cached(dst, "head", l)[:, h]
            x += dz @ Wo.T
        else:
            x += eng._cached(src, "mlp", l) - eng._cached(dst, "mlp", l)
    at = eng.layers[j].self_attn
    y = getattr(at, f"{kind}_proj")(eng.layers[j].input_layernorm(x))
    return y[:, idx * eng.hd:(idx + 1) * eng.hd]


@pytest.mark.parametrize("S,j", [([("head", 0, 1)], 1), ([("head", 1, 2)], 2), ([("mlp", 0, None)], 3),
                                 ([("head", 0, 3), ("head", 1, 0), ("mlp", 1, None), ("mlp", 2, None)], 3)])
@pytest.mark.parametrize("kind", ["q", "k", "v"])
def test_matches_weight_reconstruction(eng, S, j, kind):
    # senders at layers < j; everything between frozen, so the receiver input is clean + sum of sender deltas
    h = 1 if kind == "q" else 3  # head 3 -> KV group 1 (4 heads, 2 KV heads)
    idx = h if kind == "q" else h // (eng.H // eng.hf.config.num_key_value_heads)
    senders = [[s[1], s[2]] if s[0] == "head" else ["mlp", s[1]] for s in S]
    r = pp(eng, src="r_src", dst="r_dst", senders=senders, receivers=[[j, h, kind]])
    T = len(eng.ctx["r_dst"]["ids"])
    new = reference(eng, "r_dst", "r_src", S, j, kind, idx, None)  # [T, hd]
    p = [T - 1] if kind == "q" else list(range(T))

    def hook(mod, args, out):
        out[:, p, idx * eng.hd:(idx + 1) * eng.hd] = new[p]
    want = m_with_hooks(eng, "r_dst", [(getattr(eng.layers[j].self_attn, f"{kind}_proj"), hook)])
    assert abs(r["m_patched"] - want) < TOL
    assert abs(r["effect"]) > 5 * TOL  # not vacuous: the patched metric moved far more than the tolerance


def test_sender_pos_and_kv_pos_restrict(eng):
    # a sender patched at position 5 changes the residual only there (everything else frozen), so the receiver's k/v
    # change only at position 5: kv_pos=[2] sees nothing, kv_pos=[5] equals kv_pos='all'
    kw = dict(src="r_src", dst="r_dst", senders=[[0, 1]], receivers=[[2, 1, "k"], [2, 1, "v"]], sender_pos=[5])
    full = pp(eng, **kw)
    assert abs(full["effect"]) > 5 * TOL
    assert abs(pp(eng, kv_pos=[2], **kw)["effect"]) < TOL
    assert abs(pp(eng, kv_pos=[5], **kw)["m_patched"] - full["m_patched"]) < TOL
    # sender_pos=[5] with a q receiver at the decision position (last token): sender never reaches it
    assert abs(pp(eng, **{**kw, "receivers": [[2, 1, "q"]]})["effect"]) < TOL


def test_sweep_matches_individual(eng):
    S = [[0, 0], [0, 3], [1, 2], ["mlp", 0], ["mlp", 1], [1, 1], [0, 2]]  # more than one chunk of 6
    R = [[2, 1, "q"], [2, 1, "k"], [2, 1, "v"]]
    sw = eng.call("path_sweep", {"src": "r_src", "dst": "r_dst", "receivers": R, "senders": S, "top": 20})
    assert sw["n_senders"] == 7 and len(sw["top"]) == 7
    d = {tuple(t[:2]): t[2] for t in sw["top"]}
    for s in S:
        single = pp(eng, src="r_src", dst="r_dst", senders=[s], receivers=R)["recovery"]
        assert abs(d[tuple(s)] - single) < 2e-3
    arr = np.load(sw["array"])
    assert arr.shape == (eng.L, eng.H + 1) and np.isnan(arr[3]).all()
    # named sets: layers before the earliest receiver (2) -> 2 layers * 4 heads
    sw2 = eng.call("path_sweep", {"src": "r_src", "dst": "r_dst", "receivers": R, "top": 50})
    assert sw2["n_senders"] == 8
    sw3 = eng.call("path_sweep", {"src": "r_src", "dst": "r_dst", "receivers": "logits", "senders": "components_before"})
    assert sw3["n_senders"] == eng.L * (eng.H + 1)
    # direct-path sweep over last-layer heads: head patch from src + last MLP frozen to dst (see above)
    sw4 = eng.call("path_sweep", {"src": "r_src", "dst": "r_dst", "receivers": "logits", "senders": [[3, h] for h in range(4)],
                                  "sender_pos": "decision", "top": 4})
    m_dst, m_src = sw4["m_dst"], sw4["m_src"]
    for l, h, r in sw4["top"]:
        ivs = [{"kind": "patch", "site": "head", "layer": l, "head": h, "pos": "decision", "src": "r_src"},
               {"kind": "patch", "site": "mlp", "layer": l, "pos": "decision", "src": "r_dst"}]
        want = eng.call("run", {"ctx": "r_dst", "ivs": ivs})["metric_intervened"]
        got = pp(eng, src="r_src", dst="r_dst", senders=[[l, h]], receivers="logits", sender_pos="decision")["m_patched"]
        assert abs(want - got) < TOL


def test_mixed_receivers_and_unbaked_run(eng):
    r = pp(eng, senders=[[0, 1], ["mlp", 1]], receivers=[[2, 0, "q"], [2, 0, "k"], [3, 1, "v"], "logits"])
    assert np.isfinite(r["m_patched"])
    kv = pp(eng, senders=[[0, 1]], receivers=[[2, 2, "k"], [2, 3, "k"]])  # same KV group: deduplicated
    assert len([x for x in kv["receivers"]]) == 1
    # unbaked context: runs, readout suffix tokens simply are not patched
    r = eng.call("path_patch", {"src": "a_TT", "dst": "a_FT", "senders": [[0, 1]], "receivers": [[2, 0, "q"]]})
    assert np.isfinite(r["m_patched"])
    # all receivers of layer l+1 plus 'logits' can only be recomputed, never crash: stop-layer logic with logits
    r = pp(eng, senders=[[0, 0]], receivers=[[1, 0, "q"], "logits"])
    assert np.isfinite(r["effect"])


def test_probe_metric_path(eng):
    eng.call("dir_diffmeans", {"name": "pp2", "pos_ctxs": ["b_TT"], "neg_ctxs": ["b_FT"], "layer": 3})
    m = {"probe": "pp2", "layer": 3}
    r = pp(eng, senders=[[0, 1]], receivers=[[2, 0, "q"]], metric=m)
    assert np.isfinite(r["m_patched"])
    # probe at layer 3 over all senders/receivers of layer <=2 vs. src==dst
    z = pp(eng, src="b_FT", senders=[[0, 1]], receivers=[[2, 0, "q"]], metric=m)
    assert abs(z["effect"]) < TOL


def test_mixed_receivers_are_a_union(eng):
    """logits + q/k/v receivers: the direct delta is added on top of the q/k/v effect (it used to overwrite it)."""
    T = len(eng.ctx["r_dst"]["ids"])
    S = [("head", 0, 1), ("mlp", 1, None), ("head", 1, 2)]
    senders = [[0, 1], ["mlp", 1], [1, 2]]
    rec = [(2, 1, "q"), (2, 3, "v"), (3, 0, "k")]
    kw = dict(src="r_src", dst="r_dst", senders=senders)
    mixed = pp(eng, receivers=[list(r) for r in rec] + ["logits"], **kw)
    only = pp(eng, receivers=[list(r) for r in rec], **kw)
    direct = pp(eng, receivers="logits", **kw)
    assert abs(only["effect"] - direct["effect"]) > 10 * TOL  # non-vacuous: the two path sets differ
    assert abs(mixed["m_patched"] - direct["m_patched"]) > 10 * TOL  # not the logits-only number
    assert abs(mixed["m_patched"] - only["m_patched"]) > 10 * TOL  # not the q/k/v-only number
    # independent reference: every receiver reads (actual residual + the senders' analytic delta); the layer-3 k receiver
    # therefore sees what the layer-2 q/v receivers did to the heads of layer 2
    pre = []
    for j, h, kind in rec:
        idx = h if kind == "q" else h // (eng.H // eng.hf.config.num_key_value_heads)
        pre += qkv_add_hooks(eng, j, kind, idx, resid_delta(eng, "r_dst", "r_src", S, j, head_le=False),
                             [T - 1] if kind == "q" else list(range(T)))
    hooks = []
    delta = torch.zeros(eng.d if hasattr(eng, "d") else eng.hf.config.hidden_size)
    for site, l, h in S:
        if site == "head":
            Wo = eng.layers[l].self_attn.o_proj.weight.float()[:, h * eng.hd:(h + 1) * eng.hd]
            delta += Wo @ (eng._cached("r_src", "head", l)[T - 1, h] - eng._cached("r_dst", "head", l)[T - 1, h])
        else:
            delta += eng._cached("r_src", "mlp", l)[T - 1] - eng._cached("r_dst", "mlp", l)[T - 1]

    def fin(mod, args, out):
        h = out[0] if isinstance(out, tuple) else out
        h[:, T - 1] += delta
    hooks.append((eng.layers[eng.L - 1], fin))
    want = m_with_pre(eng, "r_dst", pre, hooks)
    assert abs(mixed["m_patched"] - want) < 5e-4
    # the old replace semantics (frozen-run q/k/v values) would give another number: the chain is not vacuous
    old = []
    for j, h, kind in rec:
        idx = h if kind == "q" else h // (eng.H // eng.hf.config.num_key_value_heads)
        new = reference(eng, "r_dst", "r_src", [s for s in S if s[1] < j], j, kind, idx, None)
        p = [T - 1] if kind == "q" else list(range(T))

        def hook(mod, args, out, new=new, p=p, idx=idx):
            out[:, p, idx * eng.hd:(idx + 1) * eng.hd] = new[p]
        old.append((getattr(eng.layers[j].self_attn, f"{kind}_proj"), hook))
    assert abs(m_with_hooks(eng, "r_dst", old + [(eng.layers[eng.L - 1], fin)]) - mixed["m_patched"]) > 10 * TOL
    # direct path alone: unchanged (delta-hook identity)
    assert direct["m_patched"] == pytest.approx(
        m_with_hooks(eng, "r_dst", [(eng.layers[eng.L - 1], fin)]), abs=5e-4)


def test_new_guards_and_output_format(eng):
    from interpctl.engine import LabError

    r = pp(eng, senders=[[0, 1]], receivers=[[2, 3, "k"], [2, 1, "q"], "logits"])
    assert r["receivers"] == [{"kind": "k", "layer": 2, "kv_group": 1}, {"kind": "q", "layer": 2, "head": 1},
                              {"kind": "logits"}]
    # unbaked context + logits receiver: the direct path cannot reach the suffix tokens -> error, not a silent 0
    with pytest.raises(LabError, match="baked"):
        eng.call("path_patch", {"src": "a_TT", "dst": "a_FT", "senders": [[0, 1]], "receivers": "logits"})
    # probe at layer 2: a receiver at layer 3 cannot influence it
    eng.call("dir_diffmeans", {"name": "ppe", "pos_ctxs": ["b_TT"], "neg_ctxs": ["b_FT"], "layer": 2})
    with pytest.raises(LabError, match="later layers"):
        pp(eng, senders=[[0, 0]], receivers=[[3, 0, "q"]], metric={"probe": "ppe", "layer": 2})
    # sweep: explicit list + layers is an error; equal src/dst fails before any compute; per-sender effects reported
    with pytest.raises(LabError, match="named sender set"):
        eng.call("path_sweep", {"src": "r_src", "dst": "r_dst", "receivers": [[2, 1, "q"]], "senders": [[0, 1]], "layers": [0, 1]})
    with pytest.raises(LabError, match="same metric"):
        eng.call("path_sweep", {"src": "r_dst", "dst": "r_dst", "receivers": [[2, 1, "q"]]})
    sw = eng.call("path_sweep", {"src": "r_src", "dst": "r_dst", "receivers": [[2, 1, "v"]], "senders": [[0, 1], [1, 0]]})
    assert len(sw["top_effect"]) == len(sw["top"]) == 2
    for t, e in zip(sw["top"], sw["top_effect"]):
        assert abs(e - t[2] * (sw["m_src"] - sw["m_dst"])) < 6e-3


# ---------------------------------------------------------------------------------------------- MLP receivers
def mlp_recv(*ls):
    return [["mlp", l] for l in ls]


def resid_delta(eng, dst, src, S, l, head_le=True):
    """[T, d] sum of the senders' output deltas that sit in the residual MLP l reads (heads of layers <= l, MLPs < l;
    head_le=False: the residual layer l's attention reads, heads of layers < l), from weights and cached activations
    (independent of the path-patching code)."""
    T = len(eng.ctx[dst]["ids"])
    x = torch.zeros(T, eng.hf.config.hidden_size)
    for site, l2, h in S:
        if site == "head" and (l2 <= l if head_le else l2 < l):
            Wo = eng.layers[l2].self_attn.o_proj.weight.float()[:, h * eng.hd:(h + 1) * eng.hd]
            x += (eng._cached(src, "head", l2)[:, h] - eng._cached(dst, "head", l2)[:, h]) @ Wo.T
        elif site == "mlp" and l2 < l:
            x += eng._cached(src, "mlp", l2) - eng._cached(dst, "mlp", l2)
    return x


def mlp_add_hook(eng, l, delta, p):
    """Pre-hook on layer l's post_attention_layernorm adding delta[p] to the (pre-norm) residual the MLP reads."""
    def hook(mod, args):
        x = args[0].clone()
        x[:, p] = x[:, p] + delta[p]
        return (x,) + tuple(args[1:])
    return eng.layers[l].post_attention_layernorm.register_forward_pre_hook(hook)


def qkv_add_hooks(eng, j, kind, idx, delta, p):
    """Handles: layer j's q/k/v slice at positions p is recomputed from the residual the layer ACTUALLY reads plus
    delta[p] (own RMSNorm written out, absolute weights @ norm(x + delta), not the difference form of the engine)."""
    box, lay = {}, eng.layers[j]

    def grab(mod, args):
        box["x"] = args[0]

    def hook(mod, args, out):
        x = box["x"][:, p] + delta[p]
        y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + lay.input_layernorm.variance_epsilon) * lay.input_layernorm.weight
        out[:, p, idx * eng.hd:(idx + 1) * eng.hd] = y @ getattr(lay.self_attn, f"{kind}_proj").weight[idx * eng.hd:(idx + 1) * eng.hd].T
    return [lay.input_layernorm.register_forward_pre_hook(grab),
            getattr(lay.self_attn, f"{kind}_proj").register_forward_hook(hook)]


def m_with_pre(eng, dst, pre, post=()):
    hs = list(pre) + [mod.register_forward_hook(fn) for mod, fn in post]
    try:
        c = eng.ctx[dst]
        return eng._eval_metric(c, eng._metric(c, None), [[]])[0]
    finally:
        for h in hs:
            h.remove()


def test_mlp_receiver_src_equals_dst_is_zero(eng):
    for S, R in [([[0, 1]], mlp_recv(1)), ([[0, 1], ["mlp", 0]], mlp_recv(1, 2, 3)),
                 ([[1, 2]], mlp_recv(1) + [[2, 0, "q"], "logits"]), ([[0, 0]], mlp_recv(3) + ["logits"])]:
        for rp in ("decision", "all", [3, 19]):
            r = pp(eng, src="b_FT", dst="b_FT", senders=S, receivers=R, receiver_pos=rp)
            assert abs(r["effect"]) < TOL and r["recovery"] is None
    r = pp(eng, senders=[[0, 1]], receivers=mlp_recv(1, 2))
    assert r["receivers"] == [{"kind": "mlp", "layer": 1}, {"kind": "mlp", "layer": 2}]


@pytest.mark.parametrize("S,ls", [([("head", 0, 1)], [1]), ([("head", 1, 2)], [1]),  # same-layer head -> MLP is allowed
                                  ([("head", 0, 3), ("mlp", 1, None)], [2]), ([("head", 2, 0), ("head", 0, 2)], [3]),
                                  ([("head", 0, 1), ("head", 1, 1), ("mlp", 0, None)], [1, 2, 3]),
                                  ([("head", 0, 1), ("mlp", 1, None)], [2, 3])])
@pytest.mark.parametrize("rp", ["decision", "all", [4, 19]])
def test_mlp_receivers_match_hand_built_two_step(eng, S, ls, rp):
    """Hand-built: every MLP receiver reads (norm of) the clean residual + the senders' summed delta at receiver_pos;
    all else runs normally (so an earlier MLP receiver's response reaches a later one)."""
    senders = [[s[1], s[2]] if s[0] == "head" else ["mlp", s[1]] for s in S]
    r = pp(eng, src="r_src", dst="r_dst", senders=senders, receivers=mlp_recv(*ls), receiver_pos=rp)
    T = len(eng.ctx["r_dst"]["ids"])
    p = eng._pos(eng.ctx["r_dst"], rp)
    hs = [mlp_add_hook(eng, l, resid_delta(eng, "r_dst", "r_src", S, l), p) for l in ls]
    want = m_with_pre(eng, "r_dst", hs)
    assert abs(r["m_patched"] - want) < TOL
    assert abs(r["effect"]) > 5 * TOL  # not vacuous


def test_mlp_receiver_literal_two_step(eng):
    """Fully hand-built with raw hooks: step 1 freezes every head and MLP output of layers <= 2 to the clean run except
    the sender (L0H1 from src) and records the input of MLP 2; step 2 runs clean with that input replaced."""
    c = eng.ctx["r_dst"]
    T = len(c["ids"])
    ids = torch.tensor([c["ids"]])
    clean = {k: [eng._cached("r_dst", k, l) for l in range(eng.L)] for k in ("head", "mlp")}
    src_head = eng._cached("r_src", "head", 0)[:, 1]
    hs, box = [], {}
    for l in range(3):
        def pre_o(mod, args, l=l):
            z = clean["head"][l].reshape(1, T, -1).clone()
            if l == 0:
                z.view(1, T, eng.H, eng.hd)[0, :, 1] = src_head
            return (z,)
        hs.append(eng.layers[l].self_attn.o_proj.register_forward_pre_hook(pre_o))
        if l < 2:
            hs.append(eng.layers[l].mlp.register_forward_hook(lambda mod, a, out, l=l: clean["mlp"][l].reshape(1, T, -1).clone()))

    class Stop(Exception):
        pass

    def grab(mod, args):
        box["x"] = args[0][0, -1].clone()
        raise Stop
    hs.append(eng.layers[2].mlp.register_forward_pre_hook(grab))
    try:
        eng.hf.model(input_ids=ids)
    except Stop:
        pass
    finally:
        for h in hs:
            h.remove()

    def rep(mod, args):
        x = args[0].clone()
        x[:, T - 1] = box["x"]  # (the metric rows carry one candidate token after the context)
        return (x,)
    h2 = eng.layers[2].mlp.register_forward_pre_hook(rep)
    try:
        want = eng._eval_metric(c, eng._metric(c, None), [[]])[0]
    finally:
        h2.remove()
    r = pp(eng, src="r_src", dst="r_dst", senders=[[0, 1]], receivers=mlp_recv(2))
    assert abs(r["m_patched"] - want) < TOL and abs(r["effect"]) > 5 * TOL


def test_completeness_last_layers(eng):
    """Every reader of the sender's output counted as a receiver reproduces the plain patch exactly."""
    L, H = eng.L - 1, eng.H
    # (a) last-layer head: its only readers are MLP L-1 and the logits
    for h in range(H):
        want = eng.call("run", {"ctx": "r_dst", "ivs": [{"kind": "patch", "site": "head", "layer": L, "head": h,
                                                          "pos": "decision", "src": "r_src"}]})["metric_intervened"]
        got = pp(eng, src="r_src", dst="r_dst", senders=[[L, h]], receivers=mlp_recv(L) + ["logits"],
                 sender_pos="decision")
        assert abs(want - got["m_patched"]) < TOL
    assert abs(got["effect"]) > 5 * TOL  # (last head)
    only = pp(eng, src="r_src", dst="r_dst", senders=[[L, H - 1]], receivers="logits", sender_pos="decision")
    assert abs(only["m_patched"] - got["m_patched"]) > 5 * TOL  # the MLP path matters: logits alone is not the total
    # (b) head of layer L-1-1: readers = q/k/v of every head of layer L-1 + MLP L-1 + logits (all positions); MLP L-2 is
    # not a receiver so it stays at the clean output = plain patch with MLP L-2 frozen to dst
    R = [[L, h, k] for h in range(H) for k in "qkv"] + mlp_recv(L) + ["logits"]
    for h in range(H):
        ivs = [{"kind": "patch", "site": "head", "layer": L - 1, "head": h, "pos": "all", "src": "r_src"},
               {"kind": "patch", "site": "mlp", "layer": L - 1, "pos": "all", "src": "r_dst"}]
        want = eng.call("run", {"ctx": "r_dst", "ivs": ivs})["metric_intervened"]
        got = pp(eng, src="r_src", dst="r_dst", senders=[[L - 1, h]], receivers=R)
        assert abs(want - got["m_patched"]) < TOL
    assert abs(got["effect"]) > 5 * TOL
    # (c) MLP of layer L-1-1 as the sender: nothing is frozen on its way, so the same receivers give the plain MLP patch
    want = eng.call("run", {"ctx": "r_dst", "ivs": [{"kind": "patch", "site": "mlp", "layer": L - 1, "pos": "all",
                                                      "src": "r_src"}]})["metric_intervened"]
    got = pp(eng, src="r_src", dst="r_dst", senders=[["mlp", L - 1]], receivers=R)
    assert abs(want - got["m_patched"]) < TOL and abs(got["effect"]) > 5 * TOL
    # leaving out the MLP receiver (or logits) loses part of the effect
    for drop in (mlp_recv(L)[0], "logits"):
        part = pp(eng, src="r_src", dst="r_dst", senders=[["mlp", L - 1]], receivers=[r for r in R if r != drop])
        assert abs(part["m_patched"] - got["m_patched"]) > 5 * TOL


def test_mixed_mlp_qkv_logits_union(eng):
    """One rule for every receiver: it reads the residual the patched run actually gives it plus the senders' direct
    delta. The layer-3 k receiver therefore sees the responses of the q/v receivers and MLP 2 of layer 2."""
    T = len(eng.ctx["r_dst"]["ids"])
    S = [("head", 0, 1), ("mlp", 1, None), ("head", 1, 2)]
    senders = [[0, 1], ["mlp", 1], [1, 2]]
    qkv = [(2, 1, "q"), (2, 3, "v"), (3, 0, "k")]
    ls = [2, 3]
    R = [list(r) for r in qkv] + mlp_recv(*ls) + ["logits"]
    kw = dict(src="r_src", dst="r_dst", senders=senders)
    mixed = pp(eng, receivers=R, **kw)
    assert abs(mixed["m_patched"] - pp(eng, receivers=R[:3] + mlp_recv(*ls), **kw)["m_patched"]) > 10 * TOL
    assert abs(mixed["m_patched"] - pp(eng, receivers=R[:3] + ["logits"], **kw)["m_patched"]) > 10 * TOL
    assert abs(mixed["m_patched"] - pp(eng, receivers=mlp_recv(*ls) + ["logits"], **kw)["m_patched"]) > 10 * TOL
    pre = []
    for j, h, kind in qkv:
        idx = h if kind == "q" else h // (eng.H // eng.hf.config.num_key_value_heads)
        pre += qkv_add_hooks(eng, j, kind, idx, resid_delta(eng, "r_dst", "r_src", S, j, head_le=False),
                             [T - 1] if kind == "q" else list(range(T)))
    for l in ls:
        pre.append(mlp_add_hook(eng, l, resid_delta(eng, "r_dst", "r_src", S, l), [T - 1]))
    delta = resid_delta(eng, "r_dst", "r_src", S, eng.L)[T - 1]  # everything the senders put in the final residual

    def fin(mod, args, out):
        h = out[0] if isinstance(out, tuple) else out
        h[:, T - 1] += delta
    assert abs(mixed["m_patched"] - m_with_pre(eng, "r_dst", pre, [(eng.layers[eng.L - 1], fin)])) < 5e-4
    # order of the receiver list does not matter
    rev = pp(eng, receivers=R[::-1], **kw)
    assert abs(rev["m_patched"] - mixed["m_patched"]) < TOL


def all_downstream(eng, l_head, l_mlp, logits=True):
    """Receivers: q/k/v of every head in layers > l_head... (q/k/v from layer l_head+1), MLPs from layer l_mlp, logits."""
    R = [[l, h, k] for l in range(l_head + 1, eng.L) for h in range(eng.H) for k in "qkv"]
    return R + mlp_recv(*range(l_mlp, eng.L)) + (["logits"] if logits else [])


@pytest.mark.parametrize("senders,l_head,l_mlp", [([[0, 0]], 0, 0), ([[0, 2]], 0, 0), ([[0, 1], [0, 3]], 0, 0),
                                                  ([[1, 1]], 1, 1), ([[1, 0], [1, 3]], 1, 1),
                                                  ([["mlp", 0]], 0, 1), ([["mlp", 1]], 1, 2), ([[2, 1]], 2, 2)])
def test_full_completeness(eng, senders, l_head, l_mlp):
    """Every downstream reader of the senders' output is a receiver (q/k/v of every head at all positions, every MLP at
    all positions, logits): path patching equals the plain patch of the same senders, exactly (all components respond)."""
    ivs = []
    for s in senders:
        iv = {"kind": "patch", "site": "mlp", "layer": s[1]} if s[0] == "mlp" else \
            {"kind": "patch", "site": "head", "layer": s[0], "head": s[1]}
        ivs.append({**iv, "pos": "all", "src": "r_src"})
    want = eng.call("run", {"ctx": "r_dst", "ivs": ivs})["metric_intervened"]
    R = all_downstream(eng, l_head, l_mlp)
    got = pp(eng, src="r_src", dst="r_dst", senders=senders, receivers=R, receiver_pos="all")
    assert abs(got["m_patched"] - want) < TOL
    assert abs(got["effect"]) > 5 * TOL  # not vacuous
    # every class of receiver matters (the sender's effect passes through it): dropping it changes the number
    for drop in (lambda r: r == "logits", lambda r: r != "logits" and r[0] == "mlp",
                 lambda r: r != "logits" and r[0] != "mlp" and r[0] == eng.L - 1,
                 lambda r: r != "logits" and r[0] != "mlp" and r[0] == l_head + 1 and r[2] != "q"):
        part = pp(eng, src="r_src", dst="r_dst", senders=senders, receivers=[r for r in R if not drop(r)],
                  receiver_pos="all")
        assert abs(part["m_patched"] - got["m_patched"]) > 3 * TOL


def test_adding_receivers_never_blocks_paths(eng):
    """Regression (replace vs add): q/k/v receivers used to overwrite their projection with the frozen-run value, so
    adding them to a list of MLP receivers + logits removed the paths sender -> MLP receiver -> later q/k/v. Now the
    layer-3 q receivers read the actual residual (MLP 0-2 receivers' responses included) plus the senders' delta."""
    kw = dict(src="r_src", dst="r_dst", senders=[[0, 1]], receiver_pos="all")
    mlps = mlp_recv(*range(eng.L)) + ["logits"]
    base = pp(eng, receivers=mlps, **kw)
    plus_q3 = pp(eng, receivers=mlps + [[3, h, "q"] for h in range(eng.H)], **kw)
    full = pp(eng, receivers=all_downstream(eng, 0, 0), **kw)
    plain = eng.call("run", {"ctx": "r_dst", "ivs": [{"kind": "patch", "site": "head", "layer": 0, "head": 1,
                                                       "pos": "all", "src": "r_src"}]})["metric_intervened"]
    assert abs(full["m_patched"] - plain) < TOL  # all readers: the plain patch
    assert abs(base["m_patched"] - plain) > 5 * TOL  # MLP + logits alone miss the q/k/v paths (not vacuous)
    assert abs(plus_q3["m_patched"] - base["m_patched"]) > 5 * TOL
    # reference: absolute weights @ norm(actual residual + delta) for the q receivers of layer 3, delta-adds elsewhere
    S = [("head", 0, 1)]
    T = len(eng.ctx["r_dst"]["ids"])
    pre = []
    for h in range(eng.H):
        pre += qkv_add_hooks(eng, 3, "q", h, resid_delta(eng, "r_dst", "r_src", S, 3, head_le=False), list(range(T)))
    for l in range(eng.L):
        pre.append(mlp_add_hook(eng, l, resid_delta(eng, "r_dst", "r_src", S, l), list(range(T))))
    delta = resid_delta(eng, "r_dst", "r_src", S, eng.L)

    def fin(mod, args, out):
        h = out[0] if isinstance(out, tuple) else out
        h[:, :T] += delta
    assert abs(plus_q3["m_patched"] - m_with_pre(eng, "r_dst", pre, [(eng.layers[eng.L - 1], fin)])) < 5e-4


def test_mlp_receiver_guards_and_sweep(eng):
    from interpctl.engine import LabError

    pp(eng, senders=[[1, 0]], receivers=mlp_recv(1))  # head sender in the MLP's own layer: fine
    for S, R in [([["mlp", 1]], mlp_recv(1)), ([[2, 0]], mlp_recv(1)), ([[1, 0]], mlp_recv(1) + [[1, 1, "q"]]),
                 ([[2, 0]], mlp_recv(1, 3))]:
        with pytest.raises(LabError, match="before"):
            pp(eng, senders=S, receivers=R)
    with pytest.raises(LabError):
        pp(eng, senders=[[0, 0]], receivers=[["mlp", 9]])
    with pytest.raises(LabError, match="bad receiver"):
        pp(eng, senders=[[0, 0]], receivers=["mlp", 1])
    # probe: an MLP receiver above the probe layer is rejected, at the probe layer it is fine
    eng.call("dir_diffmeans", {"name": "ppm", "pos_ctxs": ["b_TT"], "neg_ctxs": ["b_FT"], "layer": 2})
    with pytest.raises(LabError, match="later layers"):
        pp(eng, senders=[[0, 0]], receivers=mlp_recv(3), metric={"probe": "ppm", "layer": 2})
    r = pp(eng, senders=[[0, 0]], receivers=mlp_recv(1, 2), metric={"probe": "ppm", "layer": 2})
    assert np.isfinite(r["m_patched"])
    z = pp(eng, src="b_FT", senders=[[0, 1]], receivers=mlp_recv(2), metric={"probe": "ppm", "layer": 2})
    assert abs(z["effect"]) < TOL
    # unbaked context: runs
    assert np.isfinite(eng.call("path_patch", {"src": "a_TT", "dst": "a_FT", "senders": [[0, 1]],
                                               "receivers": mlp_recv(2) + [[3, 0, "q"]]})["m_patched"])
    # sweep with MLP receivers == single path_patch calls (more than one chunk of 6); heads of the MLP's own layer included
    R = mlp_recv(2)
    S = [[0, 0], [0, 3], [1, 2], ["mlp", 0], ["mlp", 1], [2, 1], [2, 0]]
    sw = eng.call("path_sweep", {"src": "r_src", "dst": "r_dst", "receivers": R, "senders": S, "top": 20})
    d = {tuple(t[:2]): t[2] for t in sw["top"]}
    for s in S:
        assert abs(d[tuple(s)] - pp(eng, src="r_src", dst="r_dst", senders=[s], receivers=R)["recovery"]) < 2e-3
    assert sw["receivers"] == [{"kind": "mlp", "layer": 2}]
    assert eng.call("path_sweep", {"src": "r_src", "dst": "r_dst", "receivers": R})["n_senders"] == 12  # heads of layers 0-2
    assert eng.call("path_sweep", {"src": "r_src", "dst": "r_dst", "receivers": R, "senders": "mlps_before"})["n_senders"] == 2
    assert eng.call("path_sweep", {"src": "r_src", "dst": "r_dst", "receivers": R, "senders": "components_before",
                                   "layers": [1, 3]})["n_senders"] == 2 * 4 + 1  # heads of layers 1-2, MLP 1
    mixed = eng.call("path_sweep", {"src": "r_src", "dst": "r_dst", "receivers": mlp_recv(3) + [[2, 0, "q"]],
                                    "senders": "components_before"})
    assert mixed["n_senders"] == 2 * 4 + 2  # heads before layer 2, MLPs before layer 2
    with pytest.raises(LabError, match="before"):
        eng.call("path_sweep", {"src": "r_src", "dst": "r_dst", "receivers": mlp_recv(3) + [[2, 0, "q"]], "senders": [[2, 0]]})
