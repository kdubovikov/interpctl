"""null_test and the `null` key of claim predictions, on mock-induction (2 layers, 19 words, CPU, fp32). The known positive is a
hand-written copy head; the known negative is the same model with random blocks, for which the null hypothesis is exactly true.
Checked: bit-exact restore (also after an exception, in bf16, and with an edit session open), nothing left in the session, seeds,
p-value arithmetic, the false-positive rate, refusals, and claims with and without a null."""

import json

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
from interpctl._errors import LabError  # noqa: E402
from interpctl.engine import MOCK_INDUCTION, Engine  # noqa: E402
from interpctl.ops_claim import _measure  # noqa: E402
from interpctl.ops_null import null_summary, p_value  # noqa: E402

M = {"suffix": "", "a": " t1", "b": " t2"}
HEAD = [{"kind": "patch", "site": "head", "layer": 0, "head": 0, "pos": "decision", "src": "src"}]
EFFECT = {"minus": ["metric_intervened", "metric"]}
RUN = {"op": "run", "args": {"ctx": "dst", "ivs": HEAD}, "measure": EFFECT}


def plant(e, gain=8.0):
    """L0H0 attends evenly to the prefix and copies token identity into the dimensions the unembedding reads; all else writes 0.
    Embeddings and unembedding use disjoint dimensions, so without this head the metric is 0."""
    P = dict(e.hf.named_parameters())
    with torch.no_grad():
        for p in P.values():
            if p.ndim == 2:
                p.zero_()
        for t in range(19):
            P["model.embed_tokens.weight"][t, t] = 1.0
            P["lm_head.weight"][t, 19 + t] = gain
            P["model.layers.0.self_attn.v_proj.weight"][t, t] = 1.0
            P["model.layers.0.self_attn.o_proj.weight"][19 + t, t] = 1.0
    e.cache.clear()


@pytest.fixture()
def eng(tmp_path, request):
    e = Engine(MOCK_INDUCTION, device="cpu", dtype=getattr(request, "param", "float32"), workdir=str(tmp_path))
    plant(e)
    e.op_ctx_add("src", text="<bos> t1 t7 t8", metric=M)
    e.op_ctx_add("dst", text="<bos> t2 t7 t8", metric=M)
    return e


def snap(e):
    return {k: v.detach().clone() for k, v in e.hf.state_dict().items()}


def same(e, s):
    return all(torch.equal(v, s[k]) for k, v in e.hf.state_dict().items())


# ------------------------------------------------------------------ arithmetic
def test_p_value_arithmetic():
    assert p_value(1.0, [0.0] * 19) == (0.05, 0)
    assert p_value(1.0, [0.0] * 18 + [1.0]) == (0.1, 1)  # a tie counts as extreme
    assert p_value(1.0, [0.0] * 17 + [None, None]) == (0.15, 2)  # and so does a draw without a number
    assert p_value(-1.0, [0.0] * 19, "less") == (0.05, 0) and p_value(-1.0, [0.0] * 19)[0] == 1.0
    assert null_summary(1.0, [0.0] * 18, "greater", 0.05)["beats_null"] is None  # the floor 1/19 is above alpha
    r = null_summary(1.0, [0.0, 1.0, None], "greater", 0.5)
    assert r["null"]["n_ties"] == 1 and r["null"]["n_undefined"] == 1 and r["p"] == 0.75 and r["excess"] == 0.5
    assert null_summary(1.0, [None] * 19, "greater", 0.05)["p"] == 1.0


# ------------------------------------------------------------------ positive, restore, nothing left behind
@pytest.mark.parametrize("eng", ["float32", "bfloat16"], indirect=True)
def test_planted_head_beats_the_null_and_nothing_is_left(eng):
    eng.op_dir_save("mine", [1.0] * eng.d)
    s, d, ctx = snap(eng), dict(eng.dirs), sorted(eng.ctx)
    a = eng.call("null_test", {**RUN, "precision": "full"})
    assert a["observed"] > 20 and a["p"] == 0.05 and a["beats_null"] is True and a["null"]["max"] < 10
    h = eng.call("null_test", {"op": "head_sweep", "args": {"src": "src", "dst": "dst"}, "measure": {"path": "top.0.2", "abs": True, "effect": True}})
    assert h["observed"] == pytest.approx(a["observed"], rel=1e-3) and h["beats_null"] is True
    assert same(eng, s) and eng.dirs == d and eng.dirs["mine"] is d["mine"] and sorted(eng.ctx) == ctx
    assert list((eng.workdir / "arrays").iterdir()) == []
    assert len(eng.op_journal()["entries"]) == 2  # one entry per call, none per draw
    assert eng._prec is None and not eng._save_off
    json.dumps(a)


def test_restored_after_an_exception(eng, monkeypatch):
    s, orig, n = snap(eng), eng.op_run, [0]
    flags = [getattr(p, "_is_hf_initialized", None) for p in eng.hf.parameters()]

    def boom(**k):
        n[0] += 1
        if n[0] == 4:
            assert not same(eng, s)  # it fails while a draw is loaded
            raise RuntimeError("boom")
        return orig(**k)
    monkeypatch.setattr(eng, "op_run", boom)
    d = eng.dirs
    with pytest.raises(RuntimeError, match="boom"):
        eng.call("null_test", RUN)
    assert same(eng, s) and eng.dirs is d and flags == [getattr(p, "_is_hf_initialized", None) for p in eng.hf.parameters()]


def test_open_edit_session_survives(eng):
    base = snap(eng)
    eng.op_edit_begin("x")
    eng.op_edit_apply("x", "scale", "model.layers.0.self_attn.o_proj.weight", factor=0.5)
    s = snap(eng)
    r = eng.op_null_test(**RUN)
    assert same(eng, s) and any("edited" in n for n in r["notes"])
    assert eng.op_edit_rollback("x")["bit_exact_base"] and same(eng, base)


def test_seeds_and_random_state(eng):
    torch.manual_seed(5)
    st = torch.random.get_rng_state()
    a = eng.op_null_test(**RUN)
    assert torch.equal(st, torch.random.get_rng_state())
    assert eng.op_null_test(**RUN)["null_values"] == a["null_values"]
    assert eng.op_null_test(**RUN, draws=30)["null_values"][:19] == a["null_values"]
    assert eng.op_null_test(**RUN, seed=1)["null_values"] != a["null_values"]


def test_few_draws_give_no_verdict(eng):
    r = eng.op_null_test(**RUN, draws=5)
    assert r["beats_null"] is None and r["p_floor"] == pytest.approx(1 / 6) and "draws >= 19" in r["notes"][0]


# ------------------------------------------------------------------ negative
@pytest.mark.parametrize("which", ["head_sweep", "run"])
def test_false_positive_rate_on_random_models(eng, which):
    """100 random models, 19 draws each: H0 holds, so P(p <= 0.05) = 0.05 exactly. P(more than 12 of 100) = 0.0015; seeds are fixed."""
    q = RUN if which == "run" else {"op": "head_sweep", "args": {"src": "src", "dst": "dst"}, "measure": {"path": "top.0.2", "abs": True, "effect": True}}
    ps = []
    for i in range(100):
        eng._null_reinit(10_000 + i)
        ps.append(eng.op_null_test(**q, seed=i)["p"])
    assert np.mean(np.array(ps) <= 0.05) <= 0.12 and 0.4 < np.mean(ps) < 0.65


def test_draws_change_every_block_weight_and_nothing_else(eng):
    s = snap(eng)
    eng._null_reinit(0)
    t = eng.hf.state_dict()
    assert all(torch.equal(t[k], s[k]) == (".layers." not in k or t[k].ndim < 2) for k in s)
    w = t["model.layers.1.mlp.down_proj.weight"]
    assert 0.7 < float(w.std()) / eng.hf.config.initializer_range < 1.3


# ------------------------------------------------------------------ search and refit
def test_over_reports_max_t(eng):
    for k in range(4):
        eng.op_ctx_add(f"u{k}", text=f"<bos> t1 t{k + 5} t{k + 9}")
        eng.op_ctx_add(f"w{k}", text=f"<bos> t2 t{k + 5} t{k + 9}")
    a = {"name": "p", "pos_ctxs": [f"u{k}" for k in range(4)], "neg_ctxs": [f"w{k}" for k in range(4)], "n_perm": 0, "cv": 4}
    r = eng.op_null_test("probe_train", "heldout_auc", args=a, over={"layer": [0, 1]})
    assert r["best"] == {"layer": 0} and [v["layer"] for v in r["per_value"]] == [0, 1] and "p" not in eng.dirs
    one = [eng.op_null_test("probe_train", "heldout_auc", args={**a, "layer": l})["null_values"] for l in (0, 1)]
    assert r["null_values"] == [max(x) for x in zip(*one)]


def test_refit_remakes_the_direction(eng):
    eng.op_dir_diffmeans("v", ["src"], ["dst"], 0)
    v = eng.dirs["v"]
    q = {"op": "run", "args": {"ctx": "dst", "ivs": [{"kind": "steer", "layer": 0, "dir": "v", "unit": False}]}, "measure": EFFECT}
    with pytest.raises(LabError, match="refit"):
        eng.op_null_test(**q)
    r = eng.op_null_test(**q, refit=[{"op": "dir_diffmeans", "args": {"name": "v", "pos_ctxs": ["src"], "neg_ctxs": ["dst"], "layer": 0}}])
    assert r["beats_null"] is True and eng.dirs["v"] is v
    eng.op_dir_tokens("ub", " t1", " t2")  # read off the unembedding, which the null keeps
    q["args"]["ivs"][0]["dir"] = "ub"
    assert eng.op_null_test(**q)["p"] > 0


def test_refusals(eng):
    eng.op_dir_save("mine", [1.0] * eng.d)
    eng.op_metric_add("pm", {"kind": "probe", "probe": "mine", "layer": 0})
    hs = {"op": "head_sweep", "args": {"src": "src", "dst": "dst"}}
    edge = {"op": "atp", "args": {"src": "src", "dst": "dst", "site": "edge"}}
    for kw, msg in [
        ({"op": "head_ov", "args": {}, "measure": "x"}, "cannot be re-run"),
        ({**RUN, "args": {"ctx": "dst", "nope": 1}}, "bad args"),
        ({**RUN, "measure": 3}, "measure is"),
        ({**RUN, "measure": "nope"}, "measure path"),
        ({**hs, "measure": "top.0.2"}, "recovery fraction"),
        ({**edge, "measure": "control.max_abs"}, "recovery fraction"),
        ({**edge, "measure": {"path": "control.p99_abs", "abs": True}}, "recovery fraction"),
        ({"op": "head_part_patch", "args": {"src": "src", "dst": "dst", "heads": [[0, 0]]}, "measure": "per_head.0.interaction"}, "recovery fraction"),
        ({**RUN, "draws": 0}, "draws"), ({**RUN, "alpha": 1.5}, "alpha"), ({**RUN, "tail": "both"}, "tail"), ({**RUN, "kind": "permute"}, "kind"),
        ({**RUN, "over": {"ctx": ["src"]}}, "also in args"), ({**RUN, "over": {"a": [1], "b": [2]}}, "one argument"),
        ({**RUN, "refit": [{"op": "run", "args": {}}]}, "refit is a list"),
        ({"op": "run", "args": {"ctx": "dst", "metric": "pm"}, "measure": "metric"}, "loaded weights"),
        ({"op": "run", "args": {"ctx": "dst", "metric": {"probe": "mine", "layer": 0}}, "measure": "metric"}, "loaded weights"),
    ]:
        s = snap(eng)
        with pytest.raises(LabError, match=msg):
            eng.op_null_test(**kw)
        assert same(eng, s)


def test_only_real_unembedding_directions_carry_over(eng):
    """The note of dir_save is free text: it must not pass a loaded-model direction off as one read off the unembedding."""
    eng.op_dir_save("fake", [1.0] * eng.d, note="unembed ' t1' - ' t2'")
    q = {"op": "run", "args": {"ctx": "dst", "ivs": [{"kind": "steer", "layer": 0, "dir": "fake"}]}, "measure": EFFECT}
    with pytest.raises(LabError, match="loaded weights"):
        eng.op_null_test(**q)


def test_refit_covers_only_the_names_it_makes(eng):
    fit = [{"op": "dir_diffmeans", "args": {"name": "v", "pos_ctxs": ["src"], "neg_ctxs": ["dst"], "layer": 0}}]
    eng.op_dir_save("v_other", [1.0] * eng.d)
    q = {"op": "run", "args": {"ctx": "dst", "ivs": [{"kind": "steer", "layer": 0, "dir": "v_other"}]}, "measure": EFFECT}
    with pytest.raises(LabError, match="'v_other' was made from the loaded weights"):
        eng.op_null_test(**q, refit=fit)


def test_effect_keeps_magnitudes_positive():
    """atp edge `control` is a magnitude: a negative m_src - m_dst must not flip it, but it does flip a signed recovery."""
    r = {"m_src": -1.0, "m_dst": 1.0, "recovery": 0.5, "control": {"max_abs": 0.25}}
    assert _measure(r, {"path": "control.max_abs", "effect": True}) == 0.5
    assert _measure(r, {"path": "recovery", "effect": True}) == -1.0
    assert _measure({**r, "m_src": 1.0}, {"path": "recovery", "effect": True}) is None  # no contrast, no effect


def test_partly_trained_draws_are_refused(eng, monkeypatch):
    s, init = snap(eng), eng.hf._init_weights
    monkeypatch.setattr(eng.hf, "_init_weights", lambda m: None if m is eng.arch.layers[1].mlp.down_proj else init(m))
    with pytest.raises(LabError, match="partly trained"):
        eng.op_null_test(**RUN)
    assert same(eng, s)


# ------------------------------------------------------------------ claims
def held(e, name, k0):
    its = []
    for k in range(12):
        a, b = k, k + 3
        m = {"suffix": "", "a": f" t{a}", "b": f" t{b}"}
        for c, t in (("clean", a), ("corrupt", b)):
            its.append({"text": f"<bos> t{t} t{(k + k0) % 16} t{(k + k0 + 2) % 16}", "source": f"{name}{k}", "metric": m,
                        "meta": {"cond": c, "partner": f"{name}_{2 * k}", "m": m}})
    e.op_dataset_add(name, items=its)


def pred(id, head=(0, 0), thr=10.0, **kw):
    return {"id": id, "op": "run", "args": {"ctx": "{ctx}", "metric": "{m}", "ivs": [{**HEAD[0], "layer": head[0], "head": head[1], "src": "{partner}"}]},
            "measure": EFFECT, "compare": ">=", "threshold": thr, "where": {"cond": "corrupt"}, **kw}


def test_claim_with_null(eng):
    held(eng, "h", 5)
    s = snap(eng)
    eng.op_claim_register("c", "s", [pred("plain"), pred("copy", null={}), pred("idle", head=(1, 0), thr=-1000.0, null={"draws": 39})], "h")
    reg = eng.op_claims("c")["registration"]["predictions"]
    assert "null" not in reg[0] and reg[1]["null"] == {"kind": "init", "draws": 19, "alpha": 0.05, "seed": 0, "refit": []}
    r = eng.op_claim_test("c")
    plain, copy_, idle = r["predictions"]
    assert "null" not in plain and "threshold_passed" not in plain and plain["value"] == pytest.approx(copy_["value"])
    assert copy_["passed"] and copy_["null"]["p"] == 0.05 and copy_["null"]["beats_null"]
    assert idle["threshold_passed"] and not idle["passed"] and idle["null"]["p"] > 0.05
    assert r["verdict"] == "partially" and any("untrained" in n for n in r["verdict_notes"]) and r["heldout_clean"] and same(eng, s)
    with pytest.raises(LabError, match="already tested"):
        eng.op_claim_test("c")


def test_too_little_memory_refuses_before_the_claim_is_spent(eng, monkeypatch):
    held(eng, "h", 5)
    eng.op_claim_register("c", "s", [pred("n", null={})], "h")
    monkeypatch.setattr("interpctl.ops_null._free_ram", lambda: 1)
    for call in (lambda: eng.op_null_test(**RUN), lambda: eng.op_claim_test("c")):
        with pytest.raises(LabError, match="host memory"):
            call()
    assert eng.op_claims("c")["result"] is None and not list((eng.workdir / "claims").glob("*.started"))
    monkeypatch.undo()
    assert eng.op_claim_test("c")["predictions"][0]["passed"]


def test_claim_null_checks_every_item_and_heldout_content(eng):
    held(eng, "h", 5)
    eng.op_dir_tokens("ub", " t1", " t2")
    eng.op_dir_save("mine", [1.0] * eng.d)
    for it in eng.datasets["h"]["items"]:
        it["meta"]["d"] = "mine" if it["i"] == 5 else "ub"  # a fitted direction on one later item only
    p = pred("n", null={})
    p["args"]["ivs"] = [{"kind": "steer", "layer": 0, "dir": "{d}"}]
    with pytest.raises(LabError, match="'mine' was made from the loaded weights"):
        eng.op_claim_register("c", "s", [p], "h")
    eng.op_ctx_add("a1", text="<bos> t1 t9 t9")
    eng.op_ctx_add("a2", text="<bos> t2 t9 t9")
    fit = {"op": "dir_diffmeans", "args": {"name": "z", "pos_ctxs": ["a1"], "neg_ctxs": ["a2"], "layer": 0}}
    q = pred("n", null={"refit": [fit]})
    eng.op_claim_register("c", "s", [q], "h")
    eng.op_ctx_add("a1", ids=list(eng.ctx["h_0"]["ids"]))  # the held-out tokens under another name, after registration
    with pytest.raises(LabError, match="held-out data"):
        eng.op_claim_test("c")
    assert eng.op_claims("c")["result"] is None and not list((eng.workdir / "claims").glob("*.started"))
    with pytest.raises(LabError, match="held-out data"):
        eng.op_claim_register("c2", "s", [q], "h")


def test_claim_without_null_keeps_its_hash(eng):
    from interpctl.ops_claim import _hash

    held(eng, "h", 5)
    r = eng.op_claim_register("c", "s", [pred("plain")], "h")
    rec = eng.op_claims("c")["registration"]
    assert set(rec["predictions"][0]) == {"id", "op", "args", "measure", "compare", "aggregate", "where", "threshold"}
    assert r["hash"] == _hash(eng._claim_core(rec))


def test_claim_null_refusals_and_abort(eng, monkeypatch):
    held(eng, "h", 5)
    fit = {"op": "dir_diffmeans", "args": {"name": "z", "pos_ctxs": ["h_0"], "neg_ctxs": ["h_1"], "layer": 0}}
    for p, msg in [(pred("n", null={"draws": 10}), "draws >= 19"), (pred("n", null={"foo": 1}), "keys kind"), (pred("n", null={"refit": [fit]}), "held-out"),
                   ({**pred("n", null={}), "aggregate": "all"}, "aggregate 'mean'"), ({**pred("n", null={}), "compare": "between", "threshold": [0, 1]}, "compare"),
                   ({**pred("n"), "op": "null_test"}, "not allowed")]:
        with pytest.raises(LabError, match=msg):
            eng.op_claim_register("c", "s", [p], "h")
    s = snap(eng)
    eng.op_claim_register("c", "s", [pred("n", null={})], "h")
    orig, n = eng.op_run, [0]

    def boom(**k):
        n[0] += 1
        if n[0] == 30:
            raise RuntimeError("boom")
        return orig(**k)
    monkeypatch.setattr(eng, "op_run", boom)
    with pytest.raises(LabError, match="aborted"):
        eng.op_claim_test("c")
    assert same(eng, s) and eng.op_claims("c")["result"]["verdict"] == "aborted"
