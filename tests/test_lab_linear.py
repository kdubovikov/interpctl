"""Lab on linear-recurrent toys: mock-linear (HF Qwen3-Next, two pure-linear layers) and
mock-mamba2 (HF Mamba2), CPU fp32, random weights. Exact identities through the engine's adapter (arch.py).
tests/test_lab_linear_fla.py runs the same tests on the fla mocks (GPU: identities hold to 1e-5 instead of exactly)."""

import numpy as np
import pytest
import torch

LINEAR, MAMBA = "mock-linear", "mock-mamba2"
SHAPES = {  # mock -> (family, layer kind, heads, head size)
    LINEAR: ("hf_linear", "delta", 2, 16), MAMBA: ("hf_mamba2", "ssd", 4, 32), "mock-fla-delta": ("fla_delta", "delta", 2, 32),
    "mock-fla-gdn": ("fla_delta", "delta", 2, 32), "mock-fla-rwkv7": ("fla_rwkv7", "dplr", 2, 32),
    "mock-fla-transformer": ("fla_softmax", "softmax", 4, 16)}


def init_toy(e):
    """Random weights with real spread (the default init makes every logit ~equal: identities would hold vacuously)."""
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for p in e.hf.parameters():
            if p.ndim == 2:
                p.copy_(torch.randn(p.shape, generator=g).to(p) * (0.3 if p.shape[0] == len(e.tok) else 0.4))
            elif p.ndim == 1 and p.numel() == e.d:  # norm weights: random around their identity value ('1 + w' norms: 0)
                p.add_(torch.randn(p.shape, generator=g).to(p) * 0.3)
    e.cache.clear()
    for n, seed in (("r_src", 2), ("r_dst", 3)):  # unrelated random token sequences, long enough for prefix reuse (>= 16)
        ids = torch.randint(5, len(e.tok) - 5, (24,), generator=torch.Generator().manual_seed(seed)).tolist()
        e.ctx[n] = {"name": n, "ids": ids, "text": "", "spans": {"a": [3, 8]}, "metric": {"suffix": "", "a": " yes", "b": " no"}}


def tol(e, cpu, gpu=1e-5):
    """'Exact' on CPU; across batch shapes on a GPU, 1e-5. Two ops that agree in exact arithmetic but run different
    batch shapes get 1e-5 on CPU too: float32 rounding depends on the CPU's kernels (1.9e-6 seen on a CI runner)."""
    return cpu if e.device == "cpu" else gpu


@pytest.fixture(scope="module", params=[LINEAR, MAMBA])
def eng(request, tmp_path_factory):
    pytest.importorskip("transformers")
    from interpctl.engine import Engine

    try:
        e = Engine(request.param, device="cpu", workdir=str(tmp_path_factory.mktemp("lab_linear")))
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")
    init_toy(e)
    return e


def metric(e, name):
    c = e.ctx[name]
    return e._eval_metric(c, e._metric(c, None), [[]])[0]


def iv(site, l, src, head=None, pos="all"):
    d = {"kind": "patch", "site": site, "layer": l, "pos": pos, "src": src}
    return {**d, "head": head} if head is not None else d


def sites(e):
    return ["resid", "attn", "head"] + (["mlp"] if e.arch.mlp[0] is not None else [])


def test_info_and_forward_equals_hf(eng):
    info = eng.op_info()
    fam, kind, H, hd = SHAPES[eng.model_name]
    assert info["family"] == fam and info["layer_kinds"] == [kind] * 2 and (info["heads"], info["head_dim"]) == (H, hd)
    assert info["prefix_cache"] == (fam in ("hf_linear", "hf_softmax", "fla_delta", "fla_rwkv7"))
    ids = eng.ctx["r_dst"]["ids"]
    ref = eng.hf(input_ids=torch.tensor([ids], device=eng.device), use_cache=False, logits_to_keep=1).logits[0, -1].float().log_softmax(-1).cpu()
    assert (eng._last_logprobs(ids, []) - ref).abs().max() <= tol(eng, 0.0)


@pytest.mark.parametrize("site", ["resid", "attn", "mlp", "head"])
def test_identity_patches_are_exactly_zero(eng, site):
    if site not in sites(eng):
        with pytest.raises(Exception, match="no MLP"):
            eng._resolve_ivs(eng.ctx["r_dst"], [iv(site, 0, "r_dst")])
        return
    c = eng.ctx["r_dst"]
    for l in range(eng.L):
        for h in ([0, eng.H - 1] if site == "head" else [None]):
            riv = eng._resolve_ivs(c, [iv(site, l, "r_dst", h)])
            lp, _ = eng._forward([c["ids"]] * 2, [[], riv])  # same batch
            assert (lp[0] - lp[1]).abs().max() <= tol(eng, 0.0), (site, l, h)
            a, b = eng._eval_metric(c, eng._metric(c, None), [[], riv])
            assert abs(a - b) <= tol(eng, 0.0)


def test_layer0_resid_patch_everywhere_gives_source(eng):
    c = eng.ctx["r_dst"]
    v = eng._eval_metric(c, eng._metric(c, None), [eng._resolve_ivs(c, [iv("resid", 0, "r_src")])])[0]
    assert abs(v - metric(eng, "r_src")) <= 1e-5 and abs(metric(eng, "r_src") - metric(eng, "r_dst")) > 1e-3


@pytest.mark.parametrize("l", [0, 1])
def test_head_sweep_together_equals_attn_patch(eng, l):
    hs = eng.op_head_sweep("r_src", "r_dst", pos="all", heads=[[l, h] for h in range(eng.H)], together=True)["recovery"]
    ps = np.load(eng.op_patch_sweep("r_src", "r_dst", site="attn", layers=[l], pos=["all"])["array"])[0, 0]
    assert abs(hs - ps) <= tol(eng, 1e-5)


def test_head_sweep_prefix_reuse_on_vs_off(eng):
    on = eng.op_head_sweep("r_src", "r_dst", pos="decision")
    eng.prefix_reuse = False
    try:
        off = eng.op_head_sweep("r_src", "r_dst", pos="decision")
    finally:
        eng.prefix_reuse = True
    a, b = np.load(on["array"]), np.load(off["array"])
    assert np.abs(a - b).max() <= 1e-5 and np.isfinite(a).all() and np.abs(a).max() > 1e-3
    assert off["prefix_reuse"] is False
    if eng.arch.flags.prefix_cache:
        assert on["prefix_reuse"] is True and "reuse_reason" not in on
    else:  # no prefix cache for this family yet: whole rows, same values
        assert on["prefix_reuse"] is False and eng.arch.reuse_reason == on["reuse_reason"]


def test_dla_sums_to_logit_diff(eng):
    c = eng.ctx["r_dst"]
    r = eng.op_dla("r_dst")
    ids = list(c["ids"])
    ta, tb = eng._enc(" yes")[0], eng._enc(" no")[0]
    _, got = eng._forward([ids], [[]], capture={"resid": [eng.L - 1]})
    p = len(ids) - 1
    u, const = eng._final_u((eng.W_U[ta] - eng.W_U[tb]).float().cpu(), got["resid"][eng.L - 1][0, p])
    x0 = eng.arch.embed.weight[ids[p]]
    if hasattr(eng.layers[0], "pre_norm"):  # RWKV-7 norms the embeddings inside block 0
        x0 = eng.layers[0].pre_norm(x0)
    emb = float(u @ x0.float().cpu())
    tot = r["sum_heads"] + r["sum_mlps"] + emb + const
    assert abs(tot - r["logit_diff_actual"]) <= 1e-4 and abs(r["sum_heads"]) > 1e-3


def test_lens_last_layer_equals_logit_diff(eng):
    ids = list(eng.ctx["r_dst"]["ids"])
    _, got = eng._forward([ids], [[]], capture={"resid": [eng.L - 1]})
    x = got["resid"][eng.L - 1][0, -1].to(eng.device)
    lp = torch.log_softmax(eng._logits(eng.arch.final_norm(x)).float(), -1)
    ta, tb = eng._enc(" yes")[0], eng._enc(" no")[0]
    actual = float(eng._last_logprobs(ids, [])[ta] - eng._last_logprobs(ids, [])[tb])
    assert abs(float(lp[ta] - lp[tb]) - actual) <= 1e-5
    row = eng.op_lens("r_dst", layers=[eng.L - 1])["per_layer"][0]
    assert abs(row[1] - actual) <= 5e-4 + 1e-9  # the op rounds to 3 decimals


def test_atp_head_identity_and_finite(eng):
    r = eng.op_atp("r_dst", "r_dst", site="head")
    assert "note" in r and np.abs(np.load(r["array"])).max() <= tol(eng, 0.0)
    r = eng.op_atp("r_src", "r_dst", site="head")
    est = np.load(r["array"])
    assert est.shape == (eng.L, eng.H) and np.isfinite(est).all() and np.abs(est).max() > 0
    r = eng.call("atp", {"src": "r_src", "dst": "r_dst", "site": "resid"})  # server path (inference mode)
    assert np.isfinite(np.array(r["recovery_est"])).all()


def test_path_patch_identities(eng):
    last = eng.L - 1
    heads = [[0, 0], [0, eng.H - 1]]
    recv = ["logits"] + ([["mlp", 0], ["mlp", last]] if eng.arch.mlp[0] is not None else [])
    for rec in recv:
        r = eng.op_path_patch("r_dst", "r_dst", heads, rec if rec == "logits" else [rec])
        assert abs(r["effect"]) <= tol(eng, 0.0), rec
    if eng.arch.mlp[last] is not None:  # a last-layer MLP sender with the logits receiver is the plain MLP patch
        r = eng.op_path_patch("r_src", "r_dst", [["mlp", last]], "logits")
        c = eng.ctx["r_dst"]
        plain = eng._eval_metric(c, eng._metric(c, None), [eng._resolve_ivs(c, [iv("mlp", last, "r_src")])])[0]
        assert abs(r["m_patched"] - plain) <= tol(eng, 1e-5) and abs(r["effect"]) > 1e-4
    else:  # no MLP: a last-layer head sender reaches the logits only directly
        r = eng.op_path_patch("r_src", "r_dst", [[last, 1]], "logits")
        c = eng.ctx["r_dst"]
        plain = eng._eval_metric(c, eng._metric(c, None), [eng._resolve_ivs(c, [iv("head", last, "r_src", 1)])])[0]
        assert abs(r["m_patched"] - plain) <= tol(eng, 1e-5) and abs(r["effect"]) > 1e-4


def test_qkv_receiver_on_recurrent_layer_refused(eng):
    from interpctl.engine import LabError

    if eng.arch.kind[1] == "softmax":
        pytest.skip("softmax layers have q/k/v receivers")
    for kind in "qkv":
        with pytest.raises(LabError) as e:
            eng.op_path_patch("r_src", "r_dst", [[0, 0]], [[1, 0, kind]])
        assert eng.arch.family in str(e.value) and '["mixer", l]' in str(e.value)


def test_padded_rows_equal_unpadded(eng):  # the engine right-pads batches; every family is causal
    a, b = eng.ctx["r_src"]["ids"], eng.ctx["r_dst"]["ids"][:19]
    lp, _ = eng._forward([a, b], [[], []], lp_pos=[[5, 23], [4, 18]])
    for row, ids, ps in ((0, a, [5, 23]), (1, b, [4, 18])):
        one, _ = eng._forward([ids], [[]], lp_pos=[ps])
        assert (lp[row] - one[0]).abs().max() <= 3e-5  # fp32 ulp of log-probs near -40 is 4e-6


def test_ctx_add_ids(eng):
    from interpctl.engine import LabError

    ids = eng.ctx["r_src"]["ids"]
    r = eng.op_ctx_add("by_ids", ids=ids, spans={"mid": [2, 6]})
    assert r["len"] == 24 and r["spans"] == {"mid": [2, 6]} and eng.ctx["by_ids"]["ids"] == ids
    assert eng.ctx["by_ids"]["text"] == eng.tok.decode(ids)
    with pytest.raises(LabError):
        eng.op_ctx_add("bad", ids=ids, spans={"mid": "text span"})
    with pytest.raises(LabError):
        eng.op_ctx_add("bad", text="x", ids=ids)


# --- refusals: every op of spec section 2 that a family cannot run raises a LabError naming the family and an alternative
S, D = "r_src", "r_dst"
REFUSED = {  # op -> (args, flag patch or None, families it is refused on)
    "attn": ({"ctx": D}, None), "head_part_patch": ({"src": S, "dst": D, "heads": [[0, 0]], "parts": ["pattern"]}, None),
    "head_sources": ({"ctx": D, "layer": 0, "head": 0}, None), "qk_attrib": ({"ctx": D, "layer": 0, "head": 0}, None),
    "composition": ({}, None), "head_qk": ({"layer": 0, "head": 0, "dst": ["a"], "src": ["b"]}, None),
    "head_ov": ({"layer": 0, "head": 0}, None), "ctx_positions": ({"name": "n", "base": D, "moves": []}, None),
    "ctx_positions_show": ({"name": D}, None), "das": ({"name": "d", "pairs": [[S, D]], "layer": 0}, None),
    "atp": ({"src": S, "dst": D, "site": "edge"}, None), "edit_export_lora": ({"path": "/nonexistent/x"}, None),
    "edit_ivs": ({}, None),
}


@pytest.mark.parametrize("op", sorted(REFUSED))
def test_refused_ops_name_family_and_alternative(eng, op):
    from interpctl import arch
    from interpctl.engine import LabError

    args, flag = REFUSED[op]
    if op == "head_ov" and eng.arch.kind[0] == "softmax":
        pytest.skip("fla transformer layers have OV circuits")
    if op in ("attn", "head_sources"):
        pytest.skip("delta / DPLR / Mamba2 layers (implicit attention) and fla transformer layers (kvmask) branch instead of refusing")
    old = getattr(eng.arch.flags, flag) if flag else None
    if flag:
        setattr(eng.arch.flags, flag, False)  # the mock tokenizer has a chat template
    try:
        with pytest.raises(LabError) as e:
            getattr(eng, "op_" + op)(**args)
    finally:
        if flag:
            setattr(eng.arch.flags, flag, old)
    msg = str(e.value)
    assert eng.arch.family in msg and "not available" in msg and " Use " in msg, msg
    key = "atp site=edge / method=ig" if op == "atp" else op
    assert arch.ALT[key].split(" (")[0] in msg, msg


def test_mamba2_has_no_mlp_or_generate(eng):
    from interpctl.engine import LabError

    if eng.model_name != MAMBA:
        pytest.skip("Mamba2 only")
    for call in (lambda: eng.op_patch_sweep(S, D, site="mlp"), lambda: eng.op_neuron(0, 0),
                 lambda: eng.op_path_patch(S, D, [["mlp", 0]], "logits"), lambda: eng.op_path_patch(S, D, [[0, 0]], [["mlp", 1]])):
        with pytest.raises(LabError, match="hf_mamba2.*no MLP"):
            call()
    with pytest.raises(LabError, match="hf_mamba2.*Use run"):
        eng.op_generate(D)
    with pytest.raises(LabError, match="hf_mamba2.*Use run"):
        eng.op_run(D, generate=3)


def test_generate_runs(eng):
    """generate: hf_linear decodes (its cache has no attention layer: explicit positions); hf_mamba2 refuses with a LabError."""
    from interpctl.engine import LabError

    if not eng.arch.flags.generate:
        for f in (lambda: eng.op_run("r_dst", generate=3), lambda: eng.op_generate("r_dst", n=3)):
            with pytest.raises(LabError, match="hf_mamba2"):
                f()
        return
    assert isinstance(eng.op_run("r_dst", generate=3)["generation"], str)
    assert eng.op_generate("r_dst", n=3)["n_new"] <= 3
