"""Claim checker on the random tiny Qwen3 (CPU, fp32), with datasets as the held-out data: registration is immutable,
versioned and hash-checked, placeholders fill per item (item fields and meta keys), predictions that must pass pass and ones
that must fail fail (exact identities against op_compare), the held-out rule (by source id and by content, through dataset
reads and through context names in Engine.call), test-once, the verdict rules, aborted tests, and the controls (a random
model correctly fails the induction control; a planted direction passes the null control; the built-in pair is used without
src= / dst=). Ops are called directly unless the test is about Engine.call (which rounds to 4 decimals)."""

import json

import numpy as np
import pytest

from interpctl._util import MOCK_MODEL
from interpctl.ops_claim import CTL_PAIR, _fill, _path, induction_scores

from ._ctx import two_by_two

COLORS = (" red", " green")
M = {"suffix": "", "a": " yes", "b": " no"}


@pytest.fixture()
def eng(tmp_path):
    pytest.importorskip("transformers")
    from interpctl.engine import Engine

    try:
        return Engine(MOCK_MODEL, device="cpu", workdir=str(tmp_path))
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")


def _lab_error():
    from interpctl.engine import LabError

    return LabError


def items(n_src: int, k0: int = 0, word: str = "box", per_src: int = 2):
    """n_src sources (template instances k0..k0+n_src-1); per source a clean item (red) and a corrupt item (green), equal
    length; meta keys cond / k / partner (the other item's index)."""
    out = []
    for j in range(n_src):
        k = k0 + j
        for c in range(per_src):
            col = COLORS[c % 2]
            out.append({"text": f"The {word} number {k} holds a{col} apple. Question: is the apple red? Answer:", "source": f"{word}{k}",
                        "meta": {"cond": "clean" if c % 2 == 0 else "corrupt", "k": k}})
    for i, it in enumerate(out):
        it["meta"]["partner"] = i + 1 if it["meta"]["cond"] == "clean" else i - 1
    return out


def make_ds(eng, name: str, n_src: int = 3, k0: int = 0, word: str = "box", per_src: int = 2):
    r = eng.op_dataset_add(name, items=items(n_src, k0, word, per_src), metric=M)
    for it in eng.datasets[name]["items"]:  # partner context name as a meta field ({partner_ctx} placeholder)
        it["meta"]["partner_ctx"] = f"{name}_{it['meta']['partner']}"
    return r


def pred(id="p", op="run", args=None, measure="metric", compare=">=", threshold=-1e9, aggregate="mean", **kw):
    return {"id": id, "op": op, "args": {"ctx": "{ctx}", "metric": M} if args is None else args, "measure": measure,
            "compare": compare, "threshold": threshold, "aggregate": aggregate, **kw}


def register(eng, name="c", preds=None, held="held", statement="s"):
    if held not in eng.datasets:
        make_ds(eng, held)
    return eng.op_claim_register(name=name, statement=statement, predictions=preds or [pred()], heldout=held)


def rows(eng, name, v=1, k=0):
    return dict(json.loads((eng.workdir / "claims" / f"{name}.v{v}.result.json").read_text())["predictions"][k]["rows"])


# ------------------------------------------------------------------ registration
def test_registration_is_immutable_and_versioned(eng):
    a = register(eng)
    assert a["version"] == 1 and len(a["hash"]) == 64 and a["registered_at"].endswith("Z") and a["status"] == "registered"
    assert a["dataset"] == "held" and a["n_items"] == 6 and a["n_heldout_sources"] == 3 and "10" in a["warnings"][0]
    # same name again: a new version (never an edit); registering does not look at the data, so v1's held-out set is still unseen
    b = register(eng, statement="revised")
    assert b["version"] == 2 and b["hash"] != a["hash"]
    cl = eng.op_claims()["claims"]
    assert [(c["name"], c["version"], c["status"]) for c in cl] == [("c", 1, "registered"), ("c", 2, "registered")]
    assert cl[0]["heldout"] == "dataset held: 6 items, 3 sources"
    assert eng.op_claims(name="c", version=1)["registration"]["statement"] == "s"
    assert eng.op_claims(name="c")["registration"]["statement"] == "revised"  # latest by default
    rec = eng.op_claims(name="c", version=1)["registration"]
    assert rec["heldout"] == "held" and rec["heldout_sources"] == ["box0", "box1", "box2"]
    assert [x["ctx"] for x in rec["heldout_items"]] == [f"held_{i}" for i in range(6)] and all(len(x["ids_sha"]) == 64 for x in rec["heldout_items"])
    # persisted next to the journal
    f = eng.workdir / "claims" / "c.v1.json"
    assert json.loads(f.read_text())["hash"] == a["hash"]
    # the in-memory record is not editable through the op results
    eng.op_claims(name="c", version=1)["registration"]["statement"] = "tampered copy"
    assert eng.op_claims(name="c", version=1)["registration"]["statement"] == "s"


def test_tampered_registration_refused_and_reload_checks_hash(eng):
    register(eng)
    eng._cs()["claims"]["c"][1]["rec"]["statement"] = "edited after the fact"
    with pytest.raises(_lab_error(), match="hash mismatch"):
        eng.op_claim_test("c")
    # a fresh engine on the same workdir reloads registrations; a modified file is flagged
    from interpctl.engine import Engine

    for key in ("predictions", "heldout_items"):
        f = eng.workdir / "claims" / "c.v1.json"
        d = json.loads(f.read_text())
        if key == "predictions":
            d["predictions"][0]["threshold"] = 5.0
        else:
            d["heldout_items"][0]["source"] = "box99"  # the held-out set itself is covered by the hash
        f.write_text(json.dumps(d))
        e2 = Engine(MOCK_MODEL, device="cpu", workdir=str(eng.workdir))
        make_ds(e2, "held")
        assert e2.op_claims()["claims"][0]["hash_ok"] is False
        with pytest.raises(_lab_error(), match="hash mismatch"):
            e2.op_claim_test("c")


def test_registration_validation(eng):
    LabError = _lab_error()
    make_ds(eng, "held")
    bad = [
        (dict(compare="~"), "compare must be"),
        (dict(threshold="x"), "numeric threshold"),
        (dict(compare="between", threshold=1.0), "between"),
        (dict(aggregate="frac>=2"), "aggregate"),
        (dict(op="weights_edit"), "not allowed"),
        (dict(op="dataset_add"), "not allowed"),
        (dict(op="nonexistent"), "unknown"),
        (dict(args={"ctx": "{nope}", "metric": M}), "not fields of every held-out item"),
        (dict(args={"ctx": "{TT}", "metric": M}), "not fields of every held-out item"),
        (dict(args={"ctxx": "{ctx}", "metric": M}), "bad args"),
        (dict(measure=3), "measure is"),
        (dict(where={"colour": "red"}), "not item fields"),
        (dict(where={"cond": "none"}), "matches no held-out item"),
        (dict(where={"cond": "clean"}, minus_where={"cond": "clean", "k": 99}), "matches no held-out item"),
        (dict(where={"cond": "clean"}, minus_where={"cond": "corrupt"}, pair_on=["k", "i"]), "no `where` item has a unique"),
        (dict(pair_on=["source"]), "pair_on only applies"),
        (dict(extra_key=1), "unknown keys"),
    ]
    for kw, msg in bad:
        with pytest.raises(LabError, match=msg):
            register(eng, preds=[pred(**kw)])
    with pytest.raises(LabError, match="unique"):
        register(eng, preds=[pred(id="a"), pred(id="a")])
    with pytest.raises(LabError, match="non-empty"):
        eng.op_claim_register(name="c", statement="s", predictions=[], heldout="held")
    with pytest.raises(LabError, match="name of a registered dataset"):
        eng.op_claim_register(name="c", statement="s", predictions=[pred()], heldout={"family": "synthetic", "n": 3})
    with pytest.raises(LabError, match="unknown dataset"):
        eng.op_claim_register(name="c", statement="s", predictions=[pred()], heldout="nope")
    with pytest.raises(LabError, match="claim name"):
        register(eng, name="bad name")
    assert eng.op_claims()["claims"] == []  # nothing was registered by any of the failures
    # a meta key every item has is a placeholder; one that only some items have is not (but it can be filtered on)
    eng.datasets["held"]["items"][0]["meta"]["only_here"] = "x"
    with pytest.raises(LabError, match="only_here"):
        register(eng, preds=[pred(args={"ctx": "{only_here}", "metric": M})])
    assert register(eng, preds=[pred(args={"ctx": "{partner_ctx}", "metric": M}), pred(id="w", where={"only_here": "x"})])["version"] == 1


# ------------------------------------------------------------------ placeholders / measures
def test_fill_and_path():
    ph = {"ctx": "d_0", "partner_ctx": "d_1", "i": 3}
    assert _fill({"src": "{partner_ctx}", "ivs": [{"i": "{i}", "x": "{ctx}:{i}", "y": "{unknown}", "z": "{ }"}]}, ph) == \
        {"src": "d_1", "ivs": [{"i": 3, "x": "d_0:3", "y": "{unknown}", "z": "{ }"}]}
    res = {"per_head": [[17, 1, 0.5], [3, 0, 0.1]], "d": {"k": 2.0}}
    assert _path(res, "per_head.0.2") == 0.5 and _path(res, "per_head.-1.0") == 3 and _path(res, "d.k") == 2.0
    with pytest.raises(_lab_error(), match="measure path"):
        _path(res, "d.nope")
    with pytest.raises(_lab_error(), match="measure path"):
        _path(res, "per_head.5")


def test_placeholders_fill_per_item_and_match_direct_metrics(eng):
    # per-item values come from the item's own context ({ctx}) and its partner ({partner_ctx}, a meta key); the aggregate is the
    # mean of exactly the numbers op_compare gives on those contexts
    register(eng, preds=[pred(id="clean", where={"cond": "clean"}),
                         pred(id="corrupt_patched", args={"ctx": "{ctx}", "metric": M, "ivs": [{"kind": "patch", "site": "resid", "layer": 0, "pos": "all",
                                                                                   "src": "{partner_ctx}"}]},
                              measure="metric_intervened", where={"cond": "corrupt"})])
    r = eng.op_claim_test("c")
    assert r["n_items"] == 6 and r["n_sources"] == 3 and r["dataset"] == "held"
    p0, p1 = r["predictions"]
    assert p0["n"] == 3 and p1["n"] == 3 and p0["n_sources"] == 3
    m = eng.op_compare([f"held_{i}" for i in range(6)], metric=M)["metric"]
    assert rows(eng, "c") == {f"held_{i}": pytest.approx(m[f"held_{i}"], abs=1e-12) for i in (0, 2, 4)}
    assert p0["value"] == pytest.approx(np.mean([m[f"held_{i}"] for i in (0, 2, 4)]), abs=1e-12)
    # a complete layer-0 patch from the clean partner reproduces the clean metric (question baked in: nothing unpatched)
    assert rows(eng, "c", k=1) == {f"held_{i}": pytest.approx(m[f"held_{i - 1}"], abs=1e-5) for i in (1, 3, 5)}


# ------------------------------------------------------------------ must-pass / must-fail, verdicts
def _patch_effect(src):
    """run on the item's context with a complete patch at layer 0 from `src`; value = |metric_intervened - metric|."""
    return pred(op="run", args={"ctx": "{ctx}", "metric": M, "ivs": [{"kind": "patch", "site": "resid", "layer": 0, "pos": "all", "src": src}]},
                measure={"minus": ["metric_intervened", "metric"], "abs": True})


def test_prediction_that_must_pass_and_one_that_must_fail(eng):
    ok = {**_patch_effect("{ctx}"), "id": "self_patch_is_null", "compare": "<=", "threshold": 1e-6, "aggregate": "all"}
    bad = {**_patch_effect("{partner_ctx}"), "id": "cross_patch_is_null", "compare": "<=", "threshold": 1e-9, "aggregate": "all"}
    register(eng, preds=[ok, bad])
    r = eng.op_claim_test("c")
    a, b = r["predictions"]
    assert a["passed"] and a["value"] == 1.0 and a["n_item_pass"] == a["n"] == 6
    assert not b["passed"] and b["value"] == 0.0           # red vs green differ: the patch moves the metric
    assert r["verdict"] == "partially" and r["n_pass"] == 1
    assert eng.op_claims()["claims"][0]["status"] == "tested"


def test_verdict_rules_with_known_truth(eng):
    # ground truth for the held-out data from a second engine (same weights, same texts), so the thresholds below are fixed
    # without this session ever looking at the held-out items
    from scipy import stats as ss

    from interpctl.engine import Engine

    e2 = Engine(MOCK_MODEL, device="cpu", workdir=str(eng.workdir / "truth"))
    make_ds(e2, "truth", n_src=6, k0=100, per_src=1)
    x = np.array([v for _, _, _, v in e2.op_dataset_eval("truth")["per_item"]])  # one item per source
    mean = x.mean()
    ci = [mean - ss.t.ppf(0.975, 5) * x.std(ddof=1) / np.sqrt(6), mean + ss.t.ppf(0.975, 5) * x.std(ddof=1) / np.sqrt(6)]
    assert x.std() > 0
    make_ds(eng, "h6", n_src=6, k0=100, per_src=1)
    register(eng, name="partial", held="h6", preds=[
        pred(id="mean_ok", threshold=mean - 1e-9),                         # the mean passes, its CI straddles the threshold
        pred(id="far_below", threshold=ci[0] - 0.5),                       # passes with the whole CI on the passing side
        pred(id="unreachable", threshold=ci[1] + 0.5)])                    # fails
    r = eng.op_claim_test("partial")
    p = {q["id"]: q for q in r["predictions"]}
    assert p["mean_ok"]["value"] == pytest.approx(mean, abs=1e-6) and p["mean_ok"]["ci95"] == pytest.approx(ci, abs=1e-6)
    assert p["mean_ok"]["ci95"][0] < p["mean_ok"]["ci95_boot"][0] and p["mean_ok"]["ci95"][1] > p["mean_ok"]["ci95_boot"][1]  # t wider than bootstrap
    assert p["mean_ok"]["passed"] and p["mean_ok"]["ci_supports"] is False
    assert p["far_below"]["passed"] and p["far_below"]["ci_supports"] is True
    assert not p["unreachable"]["passed"] and p["unreachable"]["ci_supports"] is False
    assert r["verdict"] == "partially" and r["n_pass"] == 2
    assert any("mean_ok" in n and "not on the passing side" in n for n in r["verdict_notes"]) and "t interval" in r["ci_method"]
    # verdict 'supported': every prediction passes with its CI wholly on the passing side, on >= 10 independent sources
    make_ds(eng, "h12", n_src=12, k0=200)
    register(eng, name="supported", held="h12", preds=[pred(id="a", threshold=-1e9), pred(id="b", compare="<=", threshold=1e9, aggregate="all")])
    r = eng.op_claim_test("supported")
    assert r["verdict"] == "supported" and r["n_sources"] == 12 and r["n_items"] == 24 and not r["verdict_notes"]
    # 27 items but only 9 sources: the sources, not the items, are the independent units
    make_ds(eng, "h9", n_src=9, k0=300, per_src=3)
    register(eng, name="nine", held="h9", preds=[pred(id="a", threshold=-1e9)])
    r = eng.op_claim_test("nine")
    assert r["n_items"] == 27 and r["n_sources"] == 9 and r["verdict"] == "partially"
    # verdict 'not supported': nothing passes
    make_ds(eng, "h4", n_src=4, k0=400)
    register(eng, name="refuted", held="h4", preds=[pred(id="a", threshold=1e9), pred(id="b", compare="<=", threshold=-1e9, aggregate="frac>=0.5")])
    r = eng.op_claim_test("refuted")
    assert r["verdict"] == "not supported" and r["n_pass"] == 0


def test_pairing_contrast_matches_direct_differences(eng):
    p = pred(id="clean_minus_corrupt", where={"cond": "clean"}, minus_where={"cond": "corrupt"}, threshold=-1e9)
    register(eng, preds=[p])
    r = eng.op_claim_test("c")
    m = eng.op_compare([f"held_{i}" for i in range(6)], metric=M)["metric"]
    want = np.mean([m[f"held_{i}"] - m[f"held_{i + 1}"] for i in (0, 2, 4)])
    t = r["predictions"][0]
    assert t["n"] == 3 and t["n_unpaired"] == 0 and t["n_sources"] == 3 and abs(t["value"] - want) < 1e-9
    assert set(rows(eng, "c")) == {"held_0-held_1", "held_2-held_3", "held_4-held_5"}
    # the stored prediction records the pairing fields (source; the filters' own field cond is left out)
    assert eng.op_claims(name="c")["registration"]["predictions"][0]["pair_on"] == ["source"]


def test_between_frac_and_missing_values(eng):
    # a measure that is not a number (the top next token's string) is missing: dropped under 'mean', a failure under 'all' / 'frac'
    ps = [pred(id="str_mean", measure="top_next.0.0", threshold=-1.0),
          pred(id="str_all", measure="top_next.0.0", threshold=-1.0, aggregate="all"),
          pred(id="between", compare="between", threshold=[-1e3, 1e3], aggregate="frac>=1.0")]
    register(eng, preds=ps)
    r = eng.op_claim_test("c")
    s_mean, s_all, btw = r["predictions"]
    assert s_all["n_missing"] == s_mean["n_missing"] == 6 and not s_all["passed"] and s_mean["value"] is None and not s_mean["passed"]
    assert btw["passed"] and btw["value"] == 1.0 and btw["n_missing"] == 0
    assert any("missing measure" in w for w in r["warnings"])


# ------------------------------------------------------------------ held-out refusal
def test_heldout_refused_when_dataset_was_evaluated(eng):
    LabError = _lab_error()
    make_ds(eng, "held")
    eng.op_dataset_show("held")                # showing is not looking
    eng.op_dataset_show("held", item=0)
    eng.op_ctx_show("held_0")
    eng.op_dataset_eval("held", n_boot=10)     # computing on it is
    with pytest.raises(LabError, match="not unseen"):
        register(eng)
    # dropping the dataset does not make its items unseen again; re-adding the same texts is caught by content ...
    eng.op_dataset_drop("held")
    with pytest.raises(LabError, match="not unseen"):
        register(eng, held="held")
    eng.op_dataset_drop("held")
    # ... and the same sources with new texts are caught by source id
    eng.op_dataset_add("again", items=[{**it, "text": it["text"].replace("apple", "pear")} for it in items(3)], metric=M)
    with pytest.raises(LabError, match="not unseen"):
        register(eng, held="again")
    # fresh texts and sources are accepted
    make_ds(eng, "fresh", k0=50)
    assert register(eng, held="fresh")["n_heldout_sources"] == 3


def test_other_dataset_readers_and_context_names_in_calls_count(eng):
    LabError = _lab_error()
    # a dataset built from contexts another op already computed on through Engine.call (the server path)
    make_ds(eng, "a", k0=10)
    eng.call("run", {"ctx": "a_0"})
    eng.op_dataset_from_contexts("one", ["a_0"], sources=["unrelated"])
    with pytest.raises(LabError, match="not unseen"):
        register(eng, held="one")
    # a context named inside a nested argument (an iv's src) counts too; registry ops (ctx_show) do not
    eng.call("ctx_show", {"name": "a_2"})
    eng.call("run", {"ctx": "a_4", "ivs": [{"kind": "patch", "site": "resid", "layer": 0, "pos": "all", "src": "a_5"}]})
    for i, seen in ((2, False), (4, True), (5, True)):
        eng.op_dataset_from_contexts(f"x{i}", [f"a_{i}"], sources=[f"u{i}"])
        if seen:
            with pytest.raises(LabError, match="not unseen"):
                register(eng, name=f"x{i}", held=f"x{i}")
        else:
            assert register(eng, name=f"x{i}", held=f"x{i}")["n_items"] == 1
    # other ops that read a dataset (here lens_fit and dir_optimize) mark its items
    for op, kw in (("lens_fit", {"kind": "tuned", "steps": 0, "dataset": "b"}),
                   ("dir_optimize", {"name": "do", "layer": 0, "steps": 1, "norm": 1.0, "dataset": "b"})):
        if "b" in eng.datasets:
            eng.op_dataset_drop("b")
        make_ds(eng, "b", k0=20 if op == "lens_fit" else 30)
        getattr(eng, f"op_{op}")(**kw)
        with pytest.raises(LabError, match="not unseen"):
            register(eng, name="b", held="b")


def test_tested_claim_is_final_and_spends_its_heldout(eng):
    register(eng)
    r = eng.op_claim_test("c")
    assert r["heldout_clean"]
    with pytest.raises(_lab_error(), match="already tested"):
        eng.op_claim_test("c")
    # its held-out set is spent for later claims
    with pytest.raises(_lab_error(), match="not unseen"):
        register(eng, name="c2")
    # re-registering the name makes version 2, which needs fresh data
    make_ds(eng, "fresh", k0=50)
    assert register(eng, held="fresh")["version"] == 2
    assert [c["status"] for c in eng.op_claims()["claims"]] == ["tested", "registered"]
    # results survive a restart; the restarted server has no datasets until they are re-added
    from interpctl.engine import Engine

    e2 = Engine(MOCK_MODEL, device="cpu", workdir=str(eng.workdir))
    cl = e2.op_claims()["claims"]
    assert [c["status"] for c in cl] == ["tested", "registered"] and cl[0]["verdict"] == r["verdict"]
    with pytest.raises(_lab_error(), match="already tested"):
        e2.op_claim_test("c", version=1)
    with pytest.raises(_lab_error(), match="unknown dataset"):
        e2.op_claim_test("c", version=2)
    make_ds(e2, "held")
    with pytest.raises(_lab_error(), match="not unseen"):  # a tested claim's held-out is spent in the new session too
        register(e2, name="again")
    make_ds(e2, "fresh", k0=50)                            # the same items re-added: v2 runs
    assert e2.op_claim_test("c", version=2)["n_items"] == 6


def test_contamination_after_registration_is_flagged(eng):
    register(eng)
    eng.op_dataset_eval("held", n_boot=10)
    r = eng.op_claim_test("c")
    assert r["heldout_clean"] is False and any("heldout_clean=false" in w and "direct op call" in w for w in r["warnings"])
    make_ds(eng, "d2", k0=60)
    register(eng, name="d", held="d2")
    eng.call("run", {"ctx": "d2_3"})  # a look through the server path is labelled by the op
    r = eng.op_claim_test("d")
    assert r["heldout_clean"] is False and any("'run'" in w for w in r["warnings"])
    # the test's own reads are not a late look, even when a prediction's op reads the dataset itself
    make_ds(eng, "d3", k0=70)
    register(eng, name="e", held="d3", preds=[pred(op="dataset_eval", args={"dataset": "d3", "n_boot": 10}, measure="mean")])
    assert eng.op_claim_test("e")["heldout_clean"] is True


def test_test_refuses_when_dataset_changed_and_leaves_the_claim_untested(eng):
    register(eng)
    eng.op_dataset_drop("held")
    eng.op_dataset_add("held", items=[{**it, "text": it["text"].replace("apple", "plum")} for it in items(3)], metric=M)
    with pytest.raises(_lab_error(), match="differs from the registered held-out set"):
        eng.op_claim_test("c")
    assert eng.op_claims()["claims"][0]["status"] == "registered"
    assert not (eng.workdir / "claims" / "c.v1.started").exists()
    eng.op_dataset_drop("held")
    make_ds(eng, "held")   # exactly the registered items again
    assert eng.op_claim_test("c")["verdict"] in ("supported", "partially", "not supported")


def test_content_hash_follows_a_re_added_context_even_when_its_ids_list_reuses_a_freed_id(eng):
    """Regression: the hash memo was keyed on (name, id(ids), len(ids)); a context re-added with other tokens of the same
    length could get a freed list's id and the old hash (seen as a flaky 'dataset differs' and could mask a changed set)."""
    from interpctl.ops_claim import ids_sha

    texts = ("The box holds a red apple.", "The box holds a red plum.")
    assert len(eng._enc(texts[0])) == len(eng._enc(texts[1]))
    for j in range(400):  # freed lists' ids are reused quickly; the old memo failed within a few dozen re-adds
        eng.op_ctx_add("x", text=texts[j % 2])
        c = eng.ctx["x"]
        assert eng._ctx_sha("x", c) == ids_sha(c["ids"]), j


def test_aborted_test_spends_the_claim(eng):
    LabError = _lab_error()
    register(eng, name="typo", preds=[pred(measure="no_such_key")])
    with pytest.raises(LabError, match="aborted"):
        eng.op_claim_test("typo")
    c = eng.op_claims()["claims"][0]
    assert c["status"] == "tested" and c["verdict"] == "aborted"
    assert (eng.workdir / "claims" / "typo.v1.started").exists()
    with pytest.raises(LabError, match="already tested"):
        eng.op_claim_test("typo")
    with pytest.raises(LabError, match="not unseen"):
        register(eng, name="typo2")
    make_ds(eng, "fresh", k0=80)
    assert register(eng, name="typo", held="fresh")["version"] == 2
    # a restart keeps it aborted and its held-out set spent
    from interpctl.engine import Engine

    e2 = Engine(MOCK_MODEL, device="cpu", workdir=str(eng.workdir))
    assert [c["verdict"] for c in e2.op_claims()["claims"]] == ["aborted", None]
    make_ds(e2, "held")
    with pytest.raises(LabError, match="not unseen"):
        register(e2, name="typo3")


def test_removed_result_file_does_not_make_a_started_test_testable_again(eng):
    from interpctl.engine import Engine

    register(eng)
    eng.op_claim_test("c")
    (eng.workdir / "claims" / "c.v1.result.json").unlink()
    e2 = Engine(MOCK_MODEL, device="cpu", workdir=str(eng.workdir))
    assert e2.op_claims()["claims"][0]["verdict"] == "aborted"
    with pytest.raises(_lab_error(), match="already tested"):
        e2.op_claim_test("c")


def test_single_source_and_few_sources_cannot_be_supported(eng):
    trivial = [pred(id="a", threshold=-1e9), pred(id="b", compare="<=", threshold=1e9, aggregate="all")]
    make_ds(eng, "one", n_src=1, k0=90)
    register(eng, name="one", held="one", preds=trivial)
    r = eng.op_claim_test("one")
    a, b = r["predictions"]
    assert r["n_sources"] == 1 and a["ci95"] is None and a["ci_supports"] is None and a["passed"] and b["passed"]
    assert r["verdict"] == "partially" and r["n_pass"] == 2 and any("does not exist" in n for n in r["verdict_notes"])
    w = register(eng, name="few", preds=trivial)["warnings"]
    assert w and "10" in w[0]
    r = eng.op_claim_test("few")                    # 3 sources: both pass, the interval clears the threshold, but too few sources
    assert r["verdict"] == "partially" and r["predictions"][0]["ci_supports"] is True and r["min_sources"] == 10
    assert any("only 3 independent sources" in n for n in r["verdict_notes"])


def test_cluster_interval_equals_t_interval_and_unbalanced_case():
    from scipy import stats as ss

    from interpctl.ops_claim import _cluster_ci

    y = np.array([0.45, 0.52, 0.31, 0.5, 0.4, 0.39, 0.47, 0.5])
    g = np.arange(8)
    h = ss.t.ppf(0.975, 7) * y.std(ddof=1) / np.sqrt(8)
    assert _cluster_ci(y, g) == pytest.approx([y.mean() - h, y.mean() + h], abs=1e-12)
    assert _cluster_ci(y[:1], g[:1]) is None
    # two items per source (balanced): the interval of the item mean equals the t interval over the source means
    y2, g2 = np.repeat(y, 2) + np.tile([0.01, -0.01], 8), np.repeat(g, 2)
    m = y2.reshape(8, 2).mean(1)
    h2 = ss.t.ppf(0.975, 7) * m.std(ddof=1) / np.sqrt(8)
    assert _cluster_ci(y2, g2) == pytest.approx([m.mean() - h2, m.mean() + h2], abs=1e-12)
    # unbalanced sources: still centred on the item mean and wider than the naive iid interval would suggest for clustered data
    y3, g3 = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0]), np.array([0, 0, 0, 0, 1, 1])
    lo, hi = _cluster_ci(y3, g3)
    assert (lo + hi) / 2 == pytest.approx(y3.mean()) and hi - lo > 1.0


# ------------------------------------------------------------------ controls
def test_controls_patch_and_atp_on_the_builtin_pair(eng):
    r = eng.op_controls(which=["patch", "atp"])
    p = r["controls"]["patch"]
    assert p["passed"] and p["identity_max_abs_change"] <= 1e-3 and p["full_patch_max_abs_error"] <= 1e-3
    assert p["pair"] == "_ctl_src -> _ctl_dst"
    a = r["controls"]["atp"]
    assert a["n_heads"] == 10 and a["spearman"] is not None and a["passed"]
    assert r["session"] == {"patch": True, "random": None, "induction": None, "atp": True} and not r["all_passed_this_session"]
    assert not any(n in eng.ctx for n, _ in CTL_PAIR)  # the controls clean up their contexts
    # the built-in pair: one word differs, equal length, readout on the last token
    eng.op_ctx_add("x", text=CTL_PAIR[0][1])
    eng.op_ctx_add("y", text=CTL_PAIR[1][1])
    a_ids, b_ids = eng.ctx["x"]["ids"], eng.ctx["y"]["ids"]
    assert len(a_ids) == len(b_ids) and sum(u != v for u, v in zip(a_ids, b_ids)) == 1


def test_controls_with_src_dst_leave_the_builtin_pair_alone(eng):
    two_by_two(eng, "z")
    r = eng.op_controls(which="patch", src="z_TT", dst="z_FF")["controls"]["patch"]
    assert r["passed"] and r["pair"] == "z_TT -> z_FF" and "z_TT" in eng.ctx
    with pytest.raises(_lab_error(), match="both src= and dst="):
        eng.op_controls(which="patch", src="z_TT")


def test_controls_null_with_a_planted_direction(eng):
    a, b = eng._enc(M["a"])[0], eng._enc(M["b"])[0]
    eng.op_dir_save("unembed", (eng.W_U[a] - eng.W_U[b]).float().tolist())
    r = eng.op_controls(which="random", dir="unembed", layer=eng.L - 1)["controls"]["random"]
    s = r["steer"]
    assert r["passed"] and s["centred"] and abs(s["real"]) > 0.5 and s["null_small_vs_real"] and s["null_rms"] <= 0.5 * abs(s["real"]) and len(s["null"]) == 20
    # the default real direction (src - dst difference of means) is nearly inert on a random model: the control says so
    d = eng.op_controls(which="random")["controls"]["random"]
    assert d["dir"] == "diffmeans(src - dst at decision)" and d["steer"]["null_small_vs_real"] in (True, False)
    # the same null draws are reproducible
    r2 = eng.op_controls(which="random", dir="unembed", layer=eng.L - 1)["controls"]["random"]
    assert r2["steer"]["null"] == s["null"]


def test_induction_score_function_and_attention_capture(eng):
    P = 7
    A = np.zeros((2, 2 * P, 2 * P))
    for i in range(P, 2 * P):
        A[0, i, i - P + 1] = 1.0   # head 0 is a perfect induction head
        A[1, i, i - P] = 1.0       # head 1 attends to the earlier copy of the same token (not induction)
    np.testing.assert_allclose(induction_scores(A, P), [1.0, 0.0])
    # the engine's capture (eager attention weights through _forward) agrees with HF's own output_attentions
    import torch

    rng = np.random.default_rng(0)
    rows_ = [[int(t) for t in rng.integers(1000, 5000, 12)] * 2 for _ in range(2)]
    S = eng._induction_matrix(rows_, 12)
    eng.hf.set_attn_implementation("eager")
    try:
        ref = np.zeros_like(S)
        for r in rows_:
            out = eng.hf(input_ids=torch.tensor([r]), output_attentions=True)
            for l, att in enumerate(out.attentions):
                ref[l] += induction_scores(att[0].float().numpy(), 12) / len(rows_)
    finally:
        eng.hf.set_attn_implementation("sdpa")
    np.testing.assert_allclose(S, ref, atol=1e-5)
    assert S.shape == (eng.L, eng.H) and (S >= 0).all() and (S <= 1).all()


def test_induction_control_fails_on_a_random_model(eng):
    r = eng.op_controls(which="induction")["controls"]["induction"]
    assert r["passed"] is False and r["max_score"] < 0.3 and abs(r["copy_gain"]) < 1.0   # no induction heads, no copying
    assert len(r["top_heads"]) == 3 and r["chance_score"] == pytest.approx(1 / 80)
    assert eng._cs()["controls"]["induction"]["passed"] is False


def test_claim_test_warns_without_controls_and_passes_with_them(eng):
    register(eng)
    w = eng.op_claim_test("c")["warnings"]
    assert any("controls not passed" in x for x in w)
    # controls that all pass give no warning (the random model fails induction/null, so plant the session state)
    make_ds(eng, "d", n_src=2, k0=500)
    register(eng, name="d", held="d")
    for k in ("patch", "random", "induction", "atp"):
        eng._cs()["controls"][k] = {"passed": True, "t": "x", "weight_edits": [], "dtype": "float32"}
    assert not any("controls" in x for x in eng.op_claim_test("d")["warnings"])
    assert eng.op_claims()["controls_ok"] is True
    # weight edits that differ from the controls' warn
    make_ds(eng, "e", n_src=2, k0=600)
    register(eng, name="e", held="e")
    eng.op_dir_save("w", [1.0] + [0.0] * (eng.d - 1))
    eng.op_weights_edit(param="model.layers.3.mlp.down_proj.weight", op="project_out", dir="w")
    try:
        w = eng.op_claim_test("e")["warnings"]
    finally:
        eng.op_weights_reset()
    assert any("weight edits" in x for x in w)


def test_claims_listing_and_registry_ops_are_exposed(eng):
    h = eng.ops_help()
    for op in ("claim_register", "claim_test", "claims", "controls"):
        assert op in h and h[op]
    assert "heldout:" in h["claim_register"] and "{ctx}" in h["claim_register"] and "dataset" in h["claim_register"]
    assert not any(op in h for op in ("scenario", "bank", "bank_compare", "edit_eval_generic"))
    assert eng.call("claims", {})["claims"] == []


def test_missing_metric_defaults_to_the_dataset_metric_or_is_refused_at_registration(eng):
    LabError = _lab_error()
    make_ds(eng, "held")  # dataset_add contexts carry no metric; the dataset's default is M
    no_metric = pred(args={"ctx": "{ctx}"})
    r = register(eng, preds=[no_metric, pred(id="ds_eval", op="dataset_eval", args={"dataset": "held"}, measure="mean")])
    rec = eng.op_claims(name="c")["registration"]
    p0, p1 = rec["predictions"]
    assert p0["args"]["metric"] == M and p0["metric_from_dataset"] is True   # fixed in the hashed record
    assert "metric_from_dataset" not in p1 and "metric" not in p1["args"]  # dataset_eval resolves the dataset metric itself
    assert r["hash"] == rec["hash"]
    t = eng.op_claim_test("c")
    assert t["verdict"] != "aborted" and t["predictions"][0]["n"] == 6 and t["predictions"][0]["n_missing"] == 0
    # no usable dataset metric: refused at registration, nothing is spent
    eng.op_dataset_add("bare", items=[it["text"] for it in items(2, k0=40)])
    eng.op_dataset_add("multi", items=[it["text"] for it in items(2, k0=50)], metric={"suffix": "", "a": [" yes", " Yes"], "b": " no"})
    for held, msg in (("bare", "no single default metric"), ("multi", "not a single readout")):
        with pytest.raises(LabError, match=msg):
            register(eng, name="r", held=held, preds=[no_metric])
    assert register(eng, name="r", held="bare", preds=[pred()])["version"] == 1  # an explicit metric= is accepted
    # contexts that have their own metric need nothing
    two_by_two(eng, "z")
    eng.op_dataset_from_contexts("own", [f"z_{c}" for c in ("TT", "TF", "FT", "FF")], sources=["a", "b", "c", "d"])
    register(eng, name="o", held="own", preds=[no_metric])
    assert "metric" not in eng.op_claims(name="o")["registration"]["predictions"][0]["args"]
