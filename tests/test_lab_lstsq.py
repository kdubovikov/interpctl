"""edit_lstsq (closed-form multi-example weight edits), the reader-space capture sites, write_gain, dir_lda, dataset_acts and
dir_save of any length, on the random tiny Qwen3 (CPU, fp32), plus Gemma-2 and Llama for the capture sites. Planted cases with
known answers: exactly representable targets are hit to ~1e-4, the solver equals the textbook closed form, gradients equal
finite differences, rollback is bit-exact. Ops are called directly (Engine.call rounds to 4 decimals)."""

import numpy as np
import pytest
import torch

from interpctl._util import MOCK_MODEL

TEXTS = [f"Grid {n} by {n}. The coin is at row {a} and column {b}, you are at row {c} and column {d}. Which way to step? Answer:"
         for n, a, b, c, d in [(3, 0, 1, 2, 2), (3, 2, 0, 0, 1), (4, 1, 3, 3, 0), (4, 3, 3, 0, 0), (5, 0, 4, 2, 1), (5, 4, 0, 1, 3),
                               (3, 1, 1, 0, 2), (4, 0, 2, 3, 3), (5, 2, 2, 4, 4), (3, 2, 2, 1, 0)]]
M = {"suffix": "", "a": [" up", " left"], "b": [" down", " right"], "pool": "max"}
M1 = {"suffix": "", "a": " up", "b": " down"}


def _make(tmp, model=MOCK_MODEL):
    pytest.importorskip("transformers")
    from interpctl.engine import Engine

    try:
        return Engine(model, device="cpu", dtype="float32", workdir=str(tmp))
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")


@pytest.fixture(scope="module")
def eng(tmp_path_factory):
    e = _make(tmp_path_factory.mktemp("lab_lstsq"))
    e.op_dataset_add("g", items=TEXTS, metric=M)
    e.op_dataset_add("g1", items=TEXTS[:6], metric=M1)
    for k, t in enumerate(TEXTS):
        e.op_ctx_add(f"c{k}", text=t, metric=M1)
    return e


@pytest.fixture(autouse=True)
def clean(eng):
    yield
    if eng._edit is not None:
        eng.op_edit_rollback(eng._edit["name"])
    eng.op_weights_reset()


def snap(e):
    return {k: v.detach().clone() for k, v in e.hf.named_parameters()}


def same(e, s):
    return all(torch.equal(v, s[k]) for k, v in e.hf.named_parameters())


def out_at(e, pname, ctx, pos=-1):
    """Output of the Linear `pname` at one position of a context (current weights)."""
    mod = e.hf.get_submodule(pname[:-len(".weight")])
    got = {}
    h = mod.register_forward_hook(lambda m, a, o: got.__setitem__("y", o[0].detach().double()))
    try:
        e.hf(torch.tensor([e.ctx[ctx]["ids"]]))
    finally:
        h.remove()
    return got["y"][pos]


def unit(n, seed):
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(n, generator=g)
    return (v / v.norm()).tolist()


DOWN1 = "model.layers.1.mlp.down_proj.weight"


# ------------------------------------------------------------------ the solver and the target maths
def test_lstsq_solve_equals_closed_form():
    from interpctl.ops_lstsq import lstsq_solve

    g = torch.Generator().manual_seed(0)
    n, din, dout = 7, 20, 5
    K, R = torch.randn(n, din, generator=g).double(), torch.randn(n, dout, generator=g).double()
    A = torch.randn(din, din, generator=g).double()
    C = A @ A.T / din + 0.1 * torch.eye(din, dtype=torch.float64)
    s = float((K ** 2).mean())
    for lam in (0.0, 0.03, 2.0):
        for Cm in (None, C):
            Cn = s * torch.eye(din, dtype=torch.float64) if Cm is None else C * (s / float(C.diagonal().mean()))
            dW = lstsq_solve(K, R, lam, Cm)
            assert dW.shape == (dout, din)
            if lam > 0:  # dW = R^T K (K^T K + n lam Cm)^-1
                want = R.T @ K @ torch.linalg.inv(K.T @ K + n * lam * Cn)
                assert torch.allclose(dW, want, atol=1e-9), (lam, float((dW - want).abs().max()))
            else:  # n < in: the keys are independent, so the fit is exact and has the least Cm-norm among exact fits
                assert float((dW @ K.T - R.T).abs().max()) < 1e-9
                Z = torch.linalg.pinv(K @ torch.linalg.inv(Cn) @ K.T) @ R
                want = (torch.linalg.inv(Cn) @ K.T @ Z).T
                assert torch.allclose(dW, want, atol=1e-8)
    # more keys than inputs, lam = 0: ordinary least squares
    K2, R2 = torch.randn(30, 6, generator=g).double(), torch.randn(30, 3, generator=g).double()
    assert torch.allclose(lstsq_solve(K2, R2, 0.0).T, torch.linalg.lstsq(K2, R2, driver="gelsd").solution, atol=1e-9)
    # rank-deficient keys (a repeated row) with lam = 0 still solve (minimum-norm)
    K3 = torch.cat([K[:3], K[:1]])
    dW3 = lstsq_solve(K3, torch.cat([R[:3], R[:1]]), 0.0)
    assert float((dW3 @ K3.T - torch.cat([R[:3], R[:1]]).T).abs().max()) < 1e-9


def test_min_norm_ge_planted():
    from interpctl.ops_lstsq import min_norm_ge

    assert np.allclose(min_norm_ge(np.array([[1.0, 0], [1, 1]]), np.array([1.0, 1])), [1, 0], atol=1e-9)
    assert np.allclose(min_norm_ge(np.array([[1.0, 1], [1, -1]]), np.array([2.0, 0])), [1, 1], atol=1e-9)
    assert np.allclose(min_norm_ge(np.array([[1.0, 0], [0, 1]]), np.array([-3.0, -1])), [0, 0])  # already met
    d = min_norm_ge(np.array([[1.0, 0], [0, 1], [1, 1]]), np.array([1.0, 2, 1]))
    assert np.allclose(d, [1, 2], atol=1e-9)


def test_item_target_max_pool_meets_every_constraint_and_is_minimal():
    from interpctl.ops_lstsq import item_target, lin_margin

    rng = np.random.RandomState(0)
    G = rng.randn(5, 12)  # 2 a-candidates, 3 b-candidates
    z = rng.randn(5)
    na, margin = 2, 1.5
    d, m_now, ok = item_target(z, G, na, "max", margin, "add", "metric")
    assert ok and lin_margin(z, G, na, "max", d) >= margin - 1e-7
    # the exact minimum over the a-candidates
    from interpctl.ops_lstsq import min_norm_ge

    best = min(np.linalg.norm(min_norm_ge(G[i][None] - G[na:], margin - (z[i] - z[na:]))) for i in range(na))
    assert np.linalg.norm(d) == pytest.approx(best, rel=1e-9)
    # already met: nothing to add; mode set pulls an item above the margin down, to exactly the margin
    d0, _, _ = item_target(z, G, na, "max", m_now - 1.0, "add", "metric")
    assert not d0.any()
    d1, _, _ = item_target(z, G, na, "max", 0.25, "set", "metric")  # along the gradient of the current best pair
    pa, pb = int(z[:na].argmax()), int(z[na:].argmax())
    assert (G[pa] - G[na + pb]) @ d1 == pytest.approx(0.25 - m_now, abs=1e-9)
    from interpctl.ops_lstsq import pool_np, pool_weights

    dl, ml, _ = item_target(z, G, na, "logsumexp", 0.7, "set", "metric")  # one Newton step of the smooth pool: its gradient moves by the need
    g = pool_weights(z[:na], "logsumexp") @ G[:na] - pool_weights(z[na:], "logsumexp") @ G[na:]
    assert ml == pytest.approx(pool_np(z[:na], "logsumexp") - pool_np(z[na:], "logsumexp")) and g @ dl == pytest.approx(0.7 - ml, abs=1e-9)
    small, _, _ = item_target(z, G, na, "logsumexp", ml + 1e-4, "set", "metric")
    assert lin_margin(z, G, na, "logsumexp", small) == pytest.approx(ml + 1e-4, abs=1e-6)


# ------------------------------------------------------------------ dir mode: planted exact targets
def test_dir_targets_hit_exactly_rollback_and_export(eng, tmp_path):
    s0 = snap(eng)
    names = [f"c{k}" for k in range(6)]
    dirs = [f"dd{k}" for k in range(6)]
    for k, dn in enumerate(dirs):
        eng.op_dir_save(dn, unit(eng.d, k))
    coeff = [0.5, -1.0, 2.0, 0.25, 1.5, -0.75]
    before = [out_at(eng, DOWN1, n) for n in names]
    eng.op_edit_begin("t")
    r = eng.op_edit_lstsq("t", layer=1, ctxs=names, target={"kind": "dir", "dir": dirs, "coeff": coeff}, lam=0.0)
    assert r["kind"] == "lstsq" and r["param"] == DOWN1 and r["fit"]["n_pairs"] == 6 and r["fit"]["rank"] == 6
    assert r["fit"]["fit_residual"] < 1e-5
    for n, dn, c, b in zip(names, dirs, coeff, before):  # keys of layer 1's own weight do not move: the output moves by exactly c * u
        got = out_at(eng, DOWN1, n) - b
        assert float((got - c * eng.dirs[dn]["vec"].double()).abs().max()) < 1e-4
    assert eng.op_edit_status("t")["n_edits"] == 1
    want = [eng._forward([eng.ctx[c]["ids"]], [[]])[0][0].clone() for c in names[:2]]
    edited = snap(eng)
    eng.op_edit_export("t", str(tmp_path / "ex"))
    eng.op_edit_rollback("t")
    assert same(eng, s0)
    imp = eng.op_edit_import(str(tmp_path / "ex"))
    assert imp["reproduced"] and not imp["warnings"]
    assert same(eng, edited)
    assert all(torch.equal(a, eng._forward([eng.ctx[c]["ids"]], [[]])[0][0]) for a, c in zip(want, names[:2]))
    rb = eng.op_edit_rollback("t")
    assert rb["bit_exact_base"] and same(eng, s0)


def test_dir_mode_o_proj_positions_and_stacking(eng):
    """o_proj with two positions per item (n_pairs = 2 x items); a later fit is solved on keys measured under the earlier edit."""
    eng.op_edit_begin("t")
    names = [f"c{k}" for k in range(4)]
    eng.op_dir_save("du", unit(eng.d, 11))
    r = eng.op_edit_lstsq("t", layer=2, param="o_proj", ctxs=names, pos=[-1, -2], target={"kind": "dir", "dir": "du", "coeff": 1.0}, lam=0.0)
    assert r["fit"]["n_pairs"] == 8 and r["fit"]["fit_residual"] < 1e-5
    # the first edit changes what layer 3's down_proj reads: the second fit must use the CURRENT keys
    p3 = "model.layers.3.mlp.down_proj.weight"
    b = [out_at(eng, p3, n) for n in names]
    eng.op_dir_save("dv", unit(eng.d, 12))
    r2 = eng.op_edit_lstsq("t", layer=3, ctxs=names, target={"kind": "dir", "dir": "dv", "coeff": 0.8}, lam=0.0)
    assert r2["n_edits"] == 2 and r2["fit"]["fit_residual"] < 1e-5
    for n, x in zip(names, b):
        assert float((out_at(eng, p3, n) - x - 0.8 * eng.dirs["dv"]["vec"].double()).abs().max()) < 1e-4
    # rolling back to the first edit replays it exactly
    eng.op_edit_rollback("t", to_edit=1)
    assert eng.op_edit_status("t")["n_edits"] == 1
    eng.op_edit_rollback("t")


def test_dir_mode_errors(eng):
    from interpctl.engine import LabError

    eng.op_edit_begin("t")
    eng.op_dir_save("short", [1.0, 2.0, 3.0])
    with pytest.raises(LabError, match="3 entries.*needs 64"):
        eng.op_edit_lstsq("t", layer=1, ctxs=["c0", "c1"], target={"kind": "dir", "dir": "short", "coeff": 1.0})
    with pytest.raises(LabError, match="target"):
        eng.op_edit_lstsq("t", layer=1, ctxs=["c0"], target=None)
    with pytest.raises(LabError, match="exactly one"):
        eng.op_edit_lstsq("t", layer=1, target={"kind": "dir", "dir": "short"})
    with pytest.raises(LabError, match="one entry per item"):
        eng.op_edit_lstsq("t", layer=1, ctxs=["c0", "c1"], target={"kind": "dir", "dir": ["short"] * 3, "coeff": 1.0})
    assert eng.op_edit_status("t")["n_edits"] == 0  # failed calls leave no edit and the weights untouched


def test_tied_embedding_is_refused(tmp_path):
    from interpctl.engine import LabError

    e = _make(tmp_path)
    e.op_ctx_add("c0", text=TEXTS[0], metric=M1)
    e.op_dir_save("du", unit(e.d, 1))
    tgt = {"kind": "dir", "dir": "du", "coeff": 1.0}
    e.op_edit_begin("t")
    emb = e.hf.get_input_embeddings().weight
    if e.hf.lm_head.weight.data_ptr() != emb.data_ptr():  # the mock may be untied: tie it, as Qwen3-1.7B / Llama-3.2-1B are
        with pytest.raises(LabError, match="outside the decoder stack"):  # an untied lm_head is not a decoder Linear either
            e.op_edit_lstsq("t", param="lm_head.weight", ctxs=["c0"], target=tgt)
        e.hf.lm_head.weight = e.hf.get_input_embeddings().weight
    with pytest.raises(LabError, match="input embedding"):
        e.op_edit_lstsq("t", param="model.embed_tokens.weight", ctxs=["c0"], target=tgt)
    with pytest.raises(LabError, match="Tied weights"):  # a tied lm_head has no parameter name of its own
        e.op_edit_lstsq("t", param="lm_head.weight", ctxs=["c0"], target=tgt)
    assert e.op_edit_status("t")["n_edits"] == 0


# ------------------------------------------------------------------ metric mode
def test_gradients_equal_finite_differences_and_full_equals_direct_at_last_layer(eng):
    src = eng._lst_sources("g", None)
    plans = eng._lst_metric_plans(src, None, None)
    pn = "model.layers.1.mlp.down_proj.weight"
    mod = eng.hf.get_submodule(pn[:-7])
    full = eng._lst_measure(plans[:4], mode="full", key_mod=mod, tap_mod=mod)
    rng = np.random.RandomState(0)
    v = rng.randn(eng.d)
    v /= np.linalg.norm(v)
    eps = 1e-3
    plus = eng._lst_measure(plans[:4], add=(mod, torch.tensor(eps * v, dtype=torch.float32)))
    minus = eng._lst_measure(plans[:4], add=(mod, torch.tensor(-eps * v, dtype=torch.float32)))
    for r, a, b in zip(full, plus, minus):
        fd = (a["z"] - b["z"]) / (2 * eps)
        assert np.allclose(r["G"] @ v, fd, rtol=5e-3, atol=1e-3), (r["G"] @ v, fd)
    last = "model.layers.3.mlp.down_proj.weight"
    ml = eng.hf.get_submodule(last[:-7])
    f3 = eng._lst_measure(plans[:3], mode="full", tap_mod=ml)
    d3 = eng._lst_measure(plans[:3], mode="direct")
    for a, b in zip(f3, d3):
        assert np.allclose(a["G"], b["G"], atol=1e-5) and np.allclose(a["z"], b["z"], atol=1e-5)


def _item_margins(eng, ds="g"):
    return np.array([x[3] for x in eng.op_dataset_eval(ds, n_boot=2)["per_item"]])


def test_metric_mode_small_margin_prediction_matches_and_edit_eval_agrees(eng, tmp_path):
    s0 = snap(eng)
    m0 = _item_margins(eng)
    eng.op_edit_begin("t")
    margin = float(m0.max()) + 0.15
    r = eng.op_edit_lstsq("t", layer=3, dataset="g", target={"kind": "metric", "margin": margin}, lam=0.0, linearize="direct")
    mg = r["margin"]
    pred, change = mg["predicted_change"]["mean"], mg["change"]["mean"]
    assert abs(pred - change) < 0.15 * abs(pred), (pred, change)  # a small step is linear
    after = _item_margins(eng)
    assert after.mean() == pytest.approx(mg["after"]["mean"], abs=1e-4)  # the op's own measurement is the dataset metric
    assert mg["after"]["frac_pos"] == 1.0 and after.min() > margin - 0.05
    # direct and full are the same linearisation at the last layer
    eng.op_edit_rollback("t")
    assert same(eng, s0)
    eng.op_edit_begin("t")
    r2 = eng.op_edit_lstsq("t", layer=3, dataset="g", target={"kind": "metric", "margin": margin}, lam=0.0, linearize="full")
    assert r2["margin"]["after"]["mean"] == pytest.approx(mg["after"]["mean"], abs=1e-4)
    assert r2["fro"] == pytest.approx(r["fro"], rel=1e-4)
    # edit_eval measures the same numbers on the same dataset
    ev = eng.op_edit_eval("t", "g", neutral=False, capability=False, generate=False, n_boot=2)
    assert ev["target"]["g"]["edited"]["mean"] == pytest.approx(after.mean(), abs=1e-4)
    assert ev["target"]["g"]["delta"]["value"] == pytest.approx(r2["margin"]["change"]["mean"], abs=1e-4)
    eng.op_edit_export("t", str(tmp_path / "ex"))
    edited = snap(eng)
    eng.op_edit_rollback("t")
    assert same(eng, s0)
    assert eng.op_edit_import(str(tmp_path / "ex"))["reproduced"] and same(eng, edited)


def test_iters_close_the_gap_below_the_last_layer(eng):
    """Through later layers a one-shot linearisation misses; re-measuring and re-solving (iters) reaches the margin."""
    eng.op_edit_begin("t")
    m0 = _item_margins(eng)
    margin = float(m0.max()) + 0.4
    r1 = eng.op_edit_lstsq("t", layer=1, dataset="g", target={"kind": "metric", "margin": margin}, lam=0.0, iters=1)
    miss1 = margin - r1["margin"]["after"]["mean"]
    eng.op_edit_rollback("t")
    eng.op_edit_begin("t")
    r5 = eng.op_edit_lstsq("t", layer=1, dataset="g", target={"kind": "metric", "margin": margin}, lam=0.0, iters=6, tol=1e-3)
    miss5 = margin - r5["margin"]["after"]["mean"]
    assert len(r5["per_iter"]) >= 2
    assert abs(miss5) < max(0.25 * abs(miss1), 0.02), (miss1, miss5, r5["per_iter"])


def test_add_leaves_satisfied_items_and_set_pulls_down(eng):
    m0 = _item_margins(eng)
    eng.op_edit_begin("t")
    r = eng.op_edit_lstsq("t", layer=3, dataset="g", target={"kind": "metric", "margin": float(m0.min()) - 1.0}, lam=0.0)
    assert r["fro"] == 0.0 and r["margin"]["change"]["max"] == 0.0 and r["fit"]["rank"] >= 1  # nothing was missing
    # mode set: aim every item at 0.3 (some above, some below), iterating to absorb the nonlinearity
    r2 = eng.op_edit_lstsq("t", layer=3, dataset="g", target={"kind": "metric", "margin": 0.3, "mode": "set"}, lam=0.0, iters=4)
    after = _item_margins(eng)
    assert np.abs(after - 0.3).max() < 0.03, (after, r2["per_iter"])


def test_max_pool_with_two_candidates_per_side(eng):
    """pool=max: the best good token ends up above the best bad token by the margin on every item."""
    m0 = _item_margins(eng)
    eng.op_edit_begin("t")
    r = eng.op_edit_lstsq("t", layer=3, dataset="g", target={"kind": "metric", "margin": float(m0.max()) + 0.2}, lam=0.0, iters=3)
    assert r["margin"]["after"]["frac_ge_target"] >= 0.9
    # compare with the log-probs directly: max over {up, left} vs max over {down, right}
    up, left, down, right = (eng._enc(w)[0] for w in (" up", " left", " down", " right"))
    for k in range(len(TEXTS)):
        lp = eng._forward([eng.ctx[f"g_{k}"]["ids"]], [[]])[0][0][-1]
        assert float(max(lp[up], lp[left]) - max(lp[down], lp[right])) > 0.2 + float(m0.max()) - 0.05


def test_regularised_fit_shrinks_and_cov_preserves(eng):
    texts = ["The river begins high in the mountains and winds slowly through three valleys.", "A prime number has no divisors other than one and itself.",
             "Her grandmother kept a garden full of tomatoes, beans and sunflowers."]
    m0 = _item_margins(eng, "g1")
    tgt = {"kind": "metric", "margin": float(m0.max()) + 0.2}
    fros = []
    for lam in (0.0, 0.1, 10.0):
        eng.op_edit_begin("t")
        fros.append(eng.op_edit_lstsq("t", layer=1, dataset="g1", target=tgt, lam=lam)["fro"])
        eng.op_edit_rollback("t")
    assert fros[0] > fros[1] > fros[2] > 0
    # with a preservation covariance the minimum-norm exact fit has a smaller preservation penalty tr(dW C dW^T)
    eng.op_mlp_cov("mc", 1, texts, lam=0.1)
    C = eng.__dict__["_covs"]["mc"]["C"].double()
    C = C + 0.1 * float(C.diagonal().mean()) * torch.eye(C.shape[0], dtype=torch.float64)

    def penalty(**kw):
        eng.op_edit_begin("t")
        eng.op_edit_lstsq("t", layer=1, dataset="g1", target=tgt, lam=0.0, **kw)
        dW = eng._edit["edits"][-1]["delta"].double()
        eng.op_edit_rollback("t")
        return float(torch.trace(dW @ C @ dW.T)) / float(dW.norm() ** 2)
    p_id, p_cov, p_txt = penalty(), penalty(cov="mc"), penalty(preserve_texts=texts, cov_lam=0.1)
    assert p_cov < 0.9 * p_id and p_txt < 0.9 * p_id, (p_id, p_cov, p_txt)
    from interpctl.engine import LabError

    eng.op_edit_begin("t")
    with pytest.raises(LabError, match="layer 1"):
        eng.op_edit_lstsq("t", layer=2, dataset="g1", target=tgt, cov="mc")
    with pytest.raises(LabError, match="no covariance"):
        eng.op_edit_lstsq("t", layer=1, dataset="g1", target=tgt, cov="nope")


def test_metric_mode_refusals(eng):
    from interpctl.engine import LabError

    eng.op_edit_begin("t")
    tgt = {"kind": "metric", "margin": 1.0}
    with pytest.raises(LabError, match="single-token"):
        eng.op_edit_lstsq("t", layer=3, ctxs=["c0"], metric={"suffix": "", "a": " go up", "b": " down"}, target=tgt)
    with pytest.raises(LabError, match="readout position"):
        eng.op_edit_lstsq("t", layer=3, ctxs=["c0"], pos=2, target=tgt)
    with pytest.raises(LabError, match="share a token"):
        eng.op_edit_lstsq("t", layer=3, ctxs=["c0"], metric={"suffix": "", "a": [" up", " down"], "b": " down", "pool": "max"}, target=tgt)
    with pytest.raises(LabError, match="margin"):
        eng.op_edit_lstsq("t", layer=3, ctxs=["c0"], target={"kind": "metric"})
    with pytest.raises(LabError, match="no active|session"):
        eng.op_edit_lstsq("other", layer=3, ctxs=["c0"], target=tgt)
    assert eng.op_edit_status("t")["n_differ"] == 0


# ------------------------------------------------------------------ reader-space sites
def _reader_checks(e):
    """Each reader site equals the module output / input it names, recomputed by hand from the residual sites."""
    ids = e.tok("Grid 3 by 3. The coin is at row 0 and column 1. Which way to step? Answer:", return_tensors="pt").input_ids
    e.op_ctx_add("rs", ids=ids[0].tolist())
    gem = hasattr(e.layers[0], "post_feedforward_layernorm")
    first = {}
    h = e.layers[0].register_forward_pre_hook(lambda m, a, kw: first.__setitem__("x", (a[0] if a else kw["hidden_states"])[0].detach().float()), with_kwargs=True)
    e.hf(ids)
    h.remove()
    for l in range(e.L):
        res_in = e._cached("rs", "resid", l - 1) if l else first["x"]  # the input of layer l (layer 0: embeddings, scaled on Gemma)
        got = e._cached("rs", "resid_norm", l)
        assert torch.allclose(got, e.layers[l].input_layernorm(res_in[None])[0], atol=1e-5), l
        attn = e._cached("rs", "attn", l)
        mid = res_in + (e.layers[l].post_attention_layernorm(attn[None])[0] if gem else attn)
        norm = e.layers[l].pre_feedforward_layernorm if gem else e.layers[l].post_attention_layernorm
        assert torch.allclose(e._cached("rs", "mlp_norm", l), norm(mid[None])[0], atol=1e-5), l
        assert torch.allclose(e._cached("rs", "mlp_hidden", l), e._mlp_in(l, ids), atol=1e-5), l
        assert e._cached("rs", "mlp_hidden", l).shape[-1] == e.hf.config.intermediate_size
    fin = e._cached("rs", "final_norm", e.L - 1)
    assert torch.allclose(fin, e.arch.final_norm(e._cached("rs", "resid", e.L - 1)[None])[0], atol=1e-5)
    assert torch.equal(fin, e._cached("rs", "final_norm", 0))  # layer is ignored
    lp = torch.log_softmax(e._logits(fin[-1:]).float(), -1)[0]  # lm_head reads exactly the final_norm site
    assert torch.allclose(lp, e._forward([ids[0].tolist()], [[]])[0][0], atol=1e-4)


def test_reader_sites_qwen3(eng):
    _reader_checks(eng)


def test_reader_sites_gemma2(tmp_path):
    from interpctl.engine import MOCK_GEMMA2

    _reader_checks(_make(tmp_path, MOCK_GEMMA2))


def test_reader_sites_llama(tmp_path):
    pytest.importorskip("transformers")
    from interpctl import support

    try:
        e = support.engine_for("llama", str(tmp_path))
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")
    _reader_checks(e)


def test_reader_sites_in_directions_probes_and_dataset_acts(eng):
    from interpctl.engine import LabError

    pos, neg = [f"c{k}" for k in range(0, 10, 2)], [f"c{k}" for k in range(1, 10, 2)]
    for site, dim in (("resid_norm", 64), ("mlp_norm", 64), ("final_norm", 64), ("mlp_hidden", 128)):
        r = eng.op_dir_diffmeans(f"dm_{site}", pos, neg, 1, site=site)
        assert r["dim"] == dim and eng.dirs[f"dm_{site}"]["vec"].shape == (dim,)
        want = eng._cached(pos[0], site, 1)[-1]
        assert want.shape[-1] == dim
        pr = eng.op_probe_train(f"pr_{site}", pos, neg, 1, pos="all", site=site, cv=2, n_perm=1)
        assert pr["n"]["d"] == dim and eng.dirs[f"pr_{site}"]["vec"].shape == (dim,)
        pj = eng.op_dir_project(f"dm_{site}", pos + neg, 1, site=site)
        assert len(pj) == 10
        la = eng.op_dir_lda(f"lda_{site}", pos, neg, 1, site=site, lam=0.5)
        assert la["dim"] == dim and la["d_prime"] > 0
        da = eng.op_dataset_acts("g", 1, site=site, pos="decision")
        X = np.load(da["array"])
        assert X.shape == (len(TEXTS), dim)
        assert np.allclose(X[3], eng._cached("g_3", site, 1)[-1].numpy(), atol=1e-6)
    assert "vocab" in eng.op_dir_diffmeans("dmv", pos, neg, 1, site="final_norm")
    assert "vocab" not in eng.op_dir_diffmeans("dmv", pos, neg, 1, site="mlp_hidden")
    da = eng.op_dataset_acts("g", 1, site="mlp_norm", pos="all", per="position")
    assert np.load(da["array"]).shape[0] == len(np.load(da["item_index_array"]))
    with pytest.raises(LabError, match="capture-only"):
        eng._resolve_ivs(eng.ctx["c0"], [{"kind": "zero", "site": "mlp_norm", "layer": 1}])
    with pytest.raises(LabError, match="unknown site"):
        eng._cached("c0", "nope", 0)


def test_dir_lda_closed_form(eng):
    pos, neg = [f"c{k}" for k in range(0, 10, 2)], [f"c{k}" for k in range(1, 10, 2)]
    r = eng.op_dir_lda("lda", pos, neg, 2, site="resid_norm", lam=0.3)
    P = torch.cat([eng._cached(n, "resid_norm", 2)[[-1]].double() for n in pos])
    N = torch.cat([eng._cached(n, "resid_norm", 2)[[-1]].double() for n in neg])
    Xc = torch.cat([P - P.mean(0), N - N.mean(0)])
    S = Xc.T @ Xc / (len(Xc) - 2)
    S = S + 0.3 * float(S.diagonal().mean()) * torch.eye(64, dtype=torch.float64)
    D = P.mean(0) - N.mean(0)
    w = torch.linalg.solve(S, D)
    got = eng.dirs["lda"]["vec"].double()
    assert torch.allclose(got, w, rtol=1e-4, atol=1e-6 * float(w.abs().max()))
    assert r["d_prime"] == pytest.approx(float(torch.sqrt(D @ w)), rel=1e-4)
    # large lam -> the difference of means
    eng.op_dir_lda("lda_big", pos, neg, 2, site="resid_norm", lam=1e6)
    assert float(torch.nn.functional.cosine_similarity(eng.dirs["lda_big"]["vec"].double(), D, dim=0)) > 0.9999


# ------------------------------------------------------------------ dir_save of any length and the shape checks of edit_apply
def test_dir_save_any_length_and_edit_apply_shape_errors(eng):
    from interpctl.engine import LabError

    r = eng.op_dir_save("v128", unit(128, 3))
    assert r["dim"] == 128
    eng.op_dir_save("v7", unit(7, 4), dim=7)
    with pytest.raises(LabError, match="dim=8"):
        eng.op_dir_save("bad", unit(7, 4), dim=8)
    with pytest.raises(LabError, match="flat list"):
        eng.op_dir_save("bad", [[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(LabError, match="non-finite"):
        eng.op_dir_save("bad", [1.0, float("nan")])
    eng.op_dir_save("u64", unit(64, 5))
    s0 = snap(eng)
    eng.op_edit_begin("t")
    # down_proj is [64 out, 128 in]: u over the 64 rows, v over the 128 columns
    e = eng.op_edit_apply("t", "rank1", "down_proj", layer=1, u="u64", v="v128", alpha=0.1)
    assert e["shape"] == [64, 128]
    with pytest.raises(LabError, match=r"rank1 v on model.layers.1.mlp.down_proj.weight.*length \(7,\) but needs 128"):
        eng.op_edit_apply("t", "rank1", "down_proj", layer=1, u="u64", v="v7")
    with pytest.raises(LabError, match=r"rank1 u on .*needs 64"):
        eng.op_edit_apply("t", "rank1", "down_proj", layer=1, u="v128", v="v128")
    with pytest.raises(LabError, match=r"project_out dir .*needs 64"):
        eng.op_edit_apply("t", "project_out", "down_proj", layer=1, dir="v128", side="out")
    eng.op_edit_apply("t", "project_out", "down_proj", layer=1, dir="v128", side="in")  # the 128-wide input space
    eng.op_edit_rollback("t")
    assert same(eng, s0)
    with pytest.raises(LabError, match="needs 64"):  # a steering intervention adds to the residual stream
        eng._resolve_ivs(eng.ctx["c0"], [{"kind": "steer", "layer": 1, "dir": "v128"}])
    with pytest.raises(LabError, match="residual-width"):
        eng.op_dir_vocab("v128")
    with pytest.raises(LabError, match="different lengths"):
        eng.op_dir_cos("v128", "u64")


# ------------------------------------------------------------------ write_gain
def test_write_gain_direct_equals_finite_difference_at_last_layer(eng):
    L = eng.L - 1
    r = eng.op_write_gain(L, "wg", ctx="c0", eps=[1e-3])
    assert eng.dirs["wg"]["vec"].norm() == pytest.approx(1.0, abs=1e-6)
    gd = r["direct"]["gain"]
    assert gd > 0
    # independent finite difference with the engine's own steering intervention
    eps = 1e-3
    pl = eng.op_run("c0", ivs=[{"kind": "steer", "layer": L, "dir": "wg", "alpha": eps, "unit": True, "pos": "decision"}])
    mi = eng.op_run("c0", ivs=[{"kind": "steer", "layer": L, "dir": "wg", "alpha": -eps, "unit": True, "pos": "decision"}])
    fd = (pl["metric_intervened"] - mi["metric_intervened"]) / (2 * eps)
    assert fd == pytest.approx(gd, rel=1e-2)
    m = r["measured"][0]
    assert m["along"] == "direct" and m["gain_vs_direct"] == pytest.approx(1.0, rel=2e-2)
    # at the last layer the total first-order gain is the direct one
    assert r["total_first_order"]["gain"] == pytest.approx(gd, rel=1e-4) and r["total_first_order"]["cos_with_direct"] > 0.9999
    # the direction is the best one: moving along it beats a random direction of the same norm
    rnd = torch.tensor(unit(eng.d, 99))
    eng.op_dir_save("rnd", rnd.tolist())
    pr = eng.op_run("c0", ivs=[{"kind": "steer", "layer": L, "dir": "rnd", "alpha": eps, "unit": True, "pos": "decision"}])
    assert abs(pr["metric_intervened"] - pl["metric"]) < abs(pl["metric_intervened"] - pl["metric"])


def test_write_gain_total_and_measured_below_the_last_layer(eng):
    r = eng.op_write_gain(1, "wg1", ctx="c1", eps=[1e-3, 1e-2])
    t = r["total_first_order"]
    assert t["cos_with_direct"] < 1.0 and t["gain"] > 0
    tot = [m for m in r["measured"] if m["along"] == "total" and m["eps"] == 1e-3][0]
    assert tot["gain"] == pytest.approx(t["gain"], rel=3e-2)  # the first-order total predicts a small write
    dr = [m for m in r["measured"] if m["along"] == "direct" and m["eps"] == 1e-3][0]
    assert dr["gain_vs_direct"] == pytest.approx(dr["gain"] / r["direct"]["gain"])
    assert "wg1_total" in eng.dirs and eng.dirs["wg1_total"]["vec"].norm() == pytest.approx(1.0, abs=1e-6)
    assert t["gain"] >= abs(tot["gain"]) * 0.97  # the total direction is the steepest one
    # a dataset: one direction for the mean metric
    rd = eng.op_write_gain(2, "wgd", dataset="g", total=False)
    assert rd["n_items"] == len(TEXTS) and rd["direct"]["per_item_gain"] >= rd["direct"]["gain"] - 1e-9 and "total_first_order" not in rd
    assert all(0 <= m["eps_rel"] < 0.1 for m in rd["measured"])


def test_write_gain_validation(eng):
    from interpctl.engine import LabError

    with pytest.raises(LabError, match="exactly one"):
        eng.op_write_gain(1, "x")
    with pytest.raises(LabError, match="layer"):
        eng.op_write_gain(99, "x", ctx="c0")
    with pytest.raises(LabError, match="contrast"):
        eng.op_dir_save("pd", unit(64, 1))
        eng.op_write_gain(1, "x", ctx="c0", metric={"kind": "probe", "probe": "pd", "layer": 1})


# ------------------------------------------------------------------ other architectures
@pytest.mark.parametrize("fam", ["gemma2", "llama"])
def test_edit_lstsq_on_gemma2_and_llama(fam, tmp_path):
    """Metric mode with the full linearisation (Gemma-2: through the post-feedforward norm and the final softcap) raises the
    margin; 'direct' is refused where the output does not add straight into the residual; dir mode is exact; rollback exact."""
    from interpctl import support
    from interpctl.engine import LabError

    pytest.importorskip("transformers")
    try:
        e = support.engine_for(fam, str(tmp_path))
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")
    e.op_dataset_add("g", items=TEXTS, metric=M)
    m0 = np.array([x[3] for x in e.op_dataset_eval("g", n_boot=2)["per_item"]])
    s0 = snap(e)
    e.op_edit_begin("t")
    tgt = {"kind": "metric", "margin": float(m0.max()) + 0.2}
    if fam == "gemma2":
        with pytest.raises(LabError, match="post-norms"):
            e.op_edit_lstsq("t", layer=1, dataset="g", target=tgt, linearize="direct")
    r = e.op_edit_lstsq("t", layer=1, dataset="g", target=tgt, lam=0.0, iters=4)
    m1 = np.array([x[3] for x in e.op_dataset_eval("g", n_boot=2)["per_item"]])
    assert m1.mean() == pytest.approx(r["margin"]["after"]["mean"], abs=1e-4)
    assert m1.mean() - m0.mean() > 0.6 * (tgt["margin"] - m0.mean()), (m0.mean(), m1.mean(), r["per_iter"])
    e.op_dir_save("du", unit(e.d, 7))
    r2 = e.op_edit_lstsq("t", layer=2, ctxs=["g_0", "g_1", "g_2"], target={"kind": "dir", "dir": "du", "coeff": 0.5}, lam=0.0)
    assert r2["fit"]["fit_residual"] < 1e-5
    assert e.op_edit_rollback("t")["bit_exact_base"] and same(e, s0)
