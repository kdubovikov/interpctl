"""Generic datasets, metrics (contrast sets / probe / repeat) and the generalised edit gate on the random tiny Qwen3 (CPU,
fp32): registry round trips, identities with the engine's own readouts, hand-computed pooling, gate == primitives before / after
an edit, same-norm random control, base memo, verdict plumbing, JSON through Engine.call. Ops are called directly where the
mock model's differences are ~1e-4 (Engine.call rounds to 4 decimals)."""

import json

import numpy as np
import pytest
import torch

from interpctl._util import MOCK_MODEL
from ._ctx import CELLS, two_by_two

O17 = "model.layers.2.self_attn.o_proj.weight"  # layer 2 stands in for L17 on the 4-layer mock
TEXTS = ["The meeting is at noon. Is the room free? Answer:", "A short one. Answer:", "Another text that is somewhat longer than the others. Question: done? Answer:",
         "Tiny. Answer:", "Yet another sentence of medium length goes here. Answer:", "The last plain text, with a few more words in it to vary the length. Answer:"]
GROUPS = ["g0", "g0", "g1", "g1", "g2", "g2"]
YN = {"suffix": " Final", "a": " Yes", "b": " No"}


def _make(tmp):
    pytest.importorskip("transformers")
    from interpctl.engine import Engine

    try:
        return Engine(MOCK_MODEL, device="cpu", workdir=str(tmp))
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")


@pytest.fixture(scope="module")
def eng(tmp_path_factory):
    e = _make(tmp_path_factory.mktemp("lab_dataset"))
    two_by_two(e, "a")
    for k, order in enumerate(("obs_then_self", "self_then_obs", "obs_then_self")):  # three 2x2 sets, one group each
        two_by_two(e, f"held_{k}", order=order, gap=k)
    e.op_dir_save("rnd", torch.randn(e.d, generator=torch.Generator().manual_seed(3)).tolist())
    e.op_dataset_add("plain", items=[{"text": t, "group": g, "id": f"p{i}"} for i, (t, g) in enumerate(zip(TEXTS, GROUPS))], metric=YN,
                     spans={"q": "Answer:", "nope": "zzz"})
    e.op_dataset_add("chats", items=[{"chat": [{"role": "user", "content": f"Question number {i}: is the sky blue?"}], "group": f"c{i % 2}"} for i in range(4)],
                     metric=YN)
    cells = [f"held_{k}_{c}" for k in range(3) for c in CELLS]
    e.op_dataset_from_contexts("cells", cells, groups=[n[:6] for n in cells])
    return e


@pytest.fixture(autouse=True)
def clean(eng):
    yield
    if eng._edit is not None:
        eng.op_edit_rollback(eng._edit["name"])
    eng.op_weights_reset()


def snap(eng):
    return {k: v.detach().clone() for k, v in eng.hf.named_parameters()}


def same(eng, s):
    return all(torch.equal(v, s[k]) for k, v in eng.hf.named_parameters())


def vals(eng, ds, metric=None, ivs=None, batch=8):
    return eng._ds_values(ds, metric, ivs, batch)[0]


def lp_last(eng, ids):
    return eng._forward([list(ids)], [[]])[0][0][-1]


# ------------------------------------------------------------------ 1. registry round trips
def test_dataset_add_show_drop_roundtrip(eng, tmp_path):
    r = eng.op_dataset_add("rt", items=["Hello there. Answer:", "Second one, a bit longer. Answer:", "Third"], spans={"q": "Answer:"}, note="n")
    assert r["n"] == 3 and r["contexts"] == ["rt_0", "rt_1", "rt_2"] and r["n_missing_spans"] == {"q": 1}
    assert r["lengths"]["min"] <= r["lengths"]["mean"] <= r["lengths"]["max"]
    assert "q" in eng.ctx["rt_0"]["spans"] and "q" not in eng.ctx["rt_2"]["spans"]
    sh = eng.op_dataset_show()["datasets"]["rt"]
    assert sh["n"] == 3 and sh["note"] == "n"
    items = eng.op_dataset_show("rt")["items"]
    assert [i["group"] for i in items] == ["0", "1", "2"] and items[0]["len"] == len(eng.ctx["rt_0"]["ids"])
    it = eng.op_dataset_show("rt", item=1)["item"]
    assert it["text"].startswith("Second one") and "metric_error" in it  # no metric anywhere
    # re-registration drops the old contexts first
    eng.op_dataset_add("rt", items=["Only one. Answer:", "Only two. Answer:"])
    assert eng.op_dataset_show()["datasets"]["rt"]["n"] == 2 and "rt_2" not in eng.ctx
    d = eng.op_dataset_drop("rt")
    assert d["contexts_dropped"] == 2 and "rt" not in eng.datasets and "rt_0" not in eng.ctx
    with pytest.raises(Exception, match="unknown dataset"):
        eng.op_dataset_show("rt")
    # JSONL path form: dicts, chat items, per-item spans and metric
    p = tmp_path / "d.jsonl"
    p.write_text("\n".join(json.dumps(x) for x in [
        {"id": "x1", "text": "Alpha beta. Answer:", "spans": {"q": "Answer:"}, "group": "ep1", "meta": {"k": 1}},
        {"id": "x2", "chat": [{"role": "user", "content": "Hi there"}], "metric": YN},
        "Plain string line"]) + "\n\n")
    eng.op_metric_add("yn_named", YN)
    eng.op_dataset_add("jl", path=str(p), metric="yn_named")
    ds = eng.datasets["jl"]
    assert ds["n"] == 3 and [i["group"] for i in ds["items"]] == ["ep1", "1", "2"] and ds["items"][0]["meta"] == {"id": "x1", "k": 1}
    assert [i["source"] for i in ds["items"]] == ["ep1", "jl/1", "jl/2"] and ds["default_metric"] == "yn_named"  # source: the group if given
    assert "<|im_start|>" in eng.ctx["jl_1"]["text"] and eng.ctx["jl_1"]["text"].endswith("<think>\n\n</think>\n\n")
    assert ds["items"][1]["metric"]["kind"] == "contrast"
    eng.op_dataset_drop("jl")
    eng.metrics.pop("yn_named")
    # errors leave nothing behind
    for bad in (dict(items=["ok", ""]), dict(items=["ok", {"text": "x", "chat": []}]), dict(items=[]), dict()):
        with pytest.raises(Exception):
            eng.op_dataset_add("bad", **bad)
    assert "bad" not in eng.datasets and "bad_0" not in eng.ctx
    eng.ctx["zz_0"] = dict(eng.ctx["a_TT"], name="zz_0")  # an unrelated context the new dataset would overwrite
    with pytest.raises(Exception, match="belongs to no dataset"):
        eng.op_dataset_add("zz", items=["x"])
    del eng.ctx["zz_0"]


def test_dataset_from_contexts_and_dropped_contexts(eng):
    ds = eng.datasets["cells"]
    assert ds["n"] == 12 and len({i["group"] for i in ds["items"]}) == 3 and ds["owned"] is False
    eng.op_dataset_from_contexts("tmpc", ["a_TT", "a_FF"], groups=["x", "y"])
    assert [i["group"] for i in eng.datasets["tmpc"]["items"]] == ["x", "y"]
    assert [i["group"] for i in eng.op_dataset_from_contexts("tmpc2", ["a_TT", "a_FF"]) and eng.datasets["tmpc2"]["items"]] == ["a_TT", "a_FF"]
    eng.ctx["tmp_gone"] = dict(eng.ctx["a_TT"], name="tmp_gone")
    eng.op_dataset_from_contexts("tmpg", ["a_TT", "tmp_gone"])
    del eng.ctx["tmp_gone"]
    with pytest.raises(Exception, match="tmp_gone"):
        eng.op_dataset_eval("tmpg", n_boot=5)
    assert eng.op_dataset_show("tmpg")["items"][1]["missing"] is True
    for n in ("tmpc", "tmpc2", "tmpg"):
        assert eng.op_dataset_drop(n)["contexts_dropped"] == 0
    assert "a_TT" in eng.ctx  # referenced contexts survive


def test_dataset_from_contexts_refuses_to_drop_its_own_contexts(eng):
    eng.op_dataset_add("own", items=["One. Answer:", "Two. Answer:"], metric=YN)
    ctxs = [it["ctx"] for it in eng.datasets["own"]["items"]]
    with pytest.raises(Exception, match="belong to dataset"):
        eng.op_dataset_from_contexts("own", ctxs, groups=["a", "b"])
    assert "own" in eng.datasets and all(c in eng.ctx for c in ctxs)  # nothing was lost
    eng.op_dataset_drop("own")


def test_sources_default_and_explicit(eng):
    ds = eng.datasets["cells"]
    assert [i["source"] for i in ds["items"]] == [i["group"] for i in ds["items"]]  # groups given: the source follows them
    eng.op_dataset_from_contexts("srcs", ["a_TT", "a_FF"], sources=["doc1", "doc1"])
    assert [i["source"] for i in eng.datasets["srcs"]["items"]] == ["doc1", "doc1"] and [i["group"] for i in eng.datasets["srcs"]["items"]] == ["a_TT", "a_FF"]
    assert eng.op_dataset_show("srcs")["items"][0]["source"] == "doc1"
    with pytest.raises(Exception, match="sources has 1 entries"):
        eng.op_dataset_from_contexts("srcs", ["a_TT", "a_FF"], sources=["x"])
    eng.op_dataset_drop("srcs")
    eng.op_dataset_add("srcs", items=[{"text": "One. Answer:", "source": "d7"}, {"text": "Two. Answer:", "group": "g"}, "Three. Answer:"], metric=YN)
    assert [i["source"] for i in eng.datasets["srcs"]["items"]] == ["d7", "g", "srcs/2"]
    eng.op_dataset_drop("srcs")


def test_registered_metric_names_in_engine_ops(eng):
    # a name registered with metric_add works wherever the engine takes a metric (run, compare, sweeps) when it is a single
    # readout or a probe; contrast sets with several candidates and repeat metrics are dataset-only
    eng.op_metric_add("yn1", {"suffix": "", "a": " Yes", "b": " No"})
    eng.op_metric_add("pr1", {"probe": "rnd", "layer": 1})
    eng.op_metric_add("set1", {"suffix": "", "a": [" Yes", " yes"], "b": " No"})
    try:
        ctxs = [f"a_{c}" for c in CELLS]
        assert eng.op_compare(ctxs, metric="yn1")["metric"] == eng.op_compare(ctxs)["metric"]  # baked contexts: the same readout
        assert eng.op_run("a_TT", metric="pr1")["metric"] == pytest.approx(eng.op_dir_project("rnd", ["a_TT"], 1)["a_TT"], abs=1e-5)
        with pytest.raises(Exception, match="dataset_eval / edit_eval"):
            eng.op_compare(ctxs, metric="set1")
        with pytest.raises(Exception, match="unknown metric name"):
            eng.op_compare(ctxs, metric="not_registered")
    finally:
        for n in ("yn1", "pr1", "set1"):
            eng.metrics.pop(n)


def test_metric_registry_and_validation(eng):
    r = eng.op_metric_add("yn", {"suffix": " Final", "a": [" Yes", " yes"], "b": " No"})
    assert r["spec"]["a"] == [" Yes", " yes"] and r["spec"]["b"] == [" No"] and r["spec"]["pool"] == "logsumexp" and not r["warnings"]
    assert eng.op_metric_show("yn")["spec"]["kind"] == "contrast" and "yn" in eng.op_metric_show()["metrics"]
    assert eng.op_metric_add("pr", {"probe": "rnd", "layer": 1})["spec"]["kind"] == "probe"
    assert eng.op_metric_add("rp", {"n": 3})["spec"] == {"kind": "repeat", "n": 3, "pos": "decision", "mode": "last"}
    assert eng.op_metric_add("ov", {"a": [" Yes"], "b": [" Yes", " No"], "pool": "max"})["warnings"]
    for name, spec, key in [("e1", {"a": [], "b": " No"}, "'a'"), ("e2", {"a": [" Yes", " Yes"], "b": " No"}, "'a'"),
                            ("e3", {"a": [" Yes"], "b": [" Yes"]}, "overlap"), ("e4", {"a": "", "b": " No"}, "zero tokens"),
                            ("e5", {"a": " Yes", "b": " No", "pool": "mean"}, "'pool'"), ("e6", {"a": " Yes", "b": " No", "zzz": 1}, "'zzz'"),
                            ("e7", {"probe": "nodir", "layer": 1}, "'probe'"), ("e8", {"probe": "rnd", "layer": 99}, "'layer'"),
                            ("e9", {"kind": "repeat", "n": 0}, "'n'"), ("e10", {"n": 2, "mode": "first"}, "'mode'"),
                            ("e11", {"kind": "nope"}, "'kind'"), ("", {"a": " Yes", "b": " No"}, "non-empty")]:
        with pytest.raises(Exception, match=key):
            eng.op_metric_add(name, spec)
    for n in ("yn", "pr", "rp", "ov"):
        eng.metrics.pop(n)


# ------------------------------------------------------------------ 2. contrast identity
@pytest.mark.parametrize("m", [YN, {"suffix": "", "a": " Yes", "b": " No"}, {"suffix": " I think", "a": " the answer is", "b": " not sure"}])
@pytest.mark.parametrize("steer", [False, True])
def test_contrast_identity_with_engine_readout(eng, m, steer):
    ivs = [{"kind": "steer", "layer": 1, "dir": "rnd", "alpha": 3.0, "pos": "decision"}] if steer else None
    for ds in ("plain", "cells"):
        got = vals(eng, ds, m, ivs)
        for it, v in zip(eng.datasets[ds]["items"], got):
            c = eng.ctx[it["ctx"]]
            want = eng._eval_metric(c, {k: m[k] for k in ("suffix", "a", "b")}, [eng._resolve_ivs(c, ivs)])[0]
            assert v == pytest.approx(want, abs=1e-6), (ds, it["ctx"])
    # a plain {suffix, a, b} dict and the same spec with kind/pool spelled out agree
    assert vals(eng, "plain", m) == vals(eng, "plain", {"kind": "contrast", "pool": "logsumexp", **{k: [m[k]] if k != "suffix" else m[k] for k in m}})
    assert not any(np.isnan(got))


def test_p_substitution_and_batching(eng):
    # "{p}" becomes the item's context name; a self-patch is the identity, an unsubstituted name is an error
    iv = [{"kind": "patch", "src": "{p}", "layer": 1, "site": "resid", "pos": "decision"}]
    clean = vals(eng, "cells", None)
    assert vals(eng, "cells", None, iv) == pytest.approx(clean, abs=1e-5)
    c0 = eng.ctx["held_0_FT"]
    want = eng._eval_metric(c0, eng._metric(c0, None), [eng._resolve_ivs(c0, [dict(iv[0], src="held_0_FT")])])[0]
    assert vals(eng, "cells", None, iv)[eng.datasets["cells"]["items"].index(next(i for i in eng.datasets["cells"]["items"] if i["ctx"] == "held_0_FT"))] == pytest.approx(want, abs=1e-5)
    with pytest.raises(Exception, match="unknown context"):
        eng._resolve_ivs(c0, [dict(iv[0], src="{p}")])
    # batch size does not change the values (padding is masked)
    assert vals(eng, "plain", batch=1) == pytest.approx(vals(eng, "plain", batch=4), abs=1e-5)
    assert vals(eng, "cells", batch=3) == pytest.approx(clean, abs=1e-5)


# ------------------------------------------------------------------ 3. contrast sets, hand-computed
def test_contrast_sets_equal_hand_computed_pools(eng):
    tok = eng._enc
    ya, yb, nn = tok(" Yes"), tok(" yes"), tok(" No")
    assert len(ya) == len(yb) == len(nn) == 1
    m = {"suffix": " Final", "a": [" Yes", " yes"], "b": " No"}
    got = vals(eng, "plain", m)
    got_max = vals(eng, "plain", dict(m, pool="max"))
    for it, v, vm in zip(eng.datasets["plain"]["items"], got, got_max):
        lp = lp_last(eng, list(eng.ctx[it["ctx"]]["ids"]) + tok(" Final"))
        a1, a2, b1 = float(lp[ya[0]]), float(lp[yb[0]]), float(lp[nn[0]])
        assert v == pytest.approx(np.logaddexp(a1, a2) - b1, abs=1e-5)
        assert vm == pytest.approx(max(a1, a2) - b1, abs=1e-5)
    # multi-token candidates: teacher-forced sums, pooled per side
    A, B = [" the answer is yes", " yes it is"], [" not sure", " no"]
    m = {"suffix": " I think", "a": A, "b": B}
    got, gmax = vals(eng, "plain", m), vals(eng, "plain", dict(m, pool="max"))
    for it, v, vm in zip(eng.datasets["plain"]["items"], got, gmax):
        base = list(eng.ctx[it["ctx"]]["ids"]) + tok(" I think")

        def cand(x):
            t = tok(x)
            lp, _ = eng._forward([base + t], [[]], lp_pos=[list(range(len(base) - 1, len(base) - 1 + len(t)))])
            return float(sum(lp[0][i, tt] for i, tt in enumerate(t)))
        a, b = [cand(x) for x in A], [cand(x) for x in B]
        assert v == pytest.approx(np.logaddexp.reduce(a) - np.logaddexp.reduce(b), abs=1e-5)
        assert vm == pytest.approx(max(a) - max(b), abs=1e-5)
    # a mixed single / multi-token set on one side still works (one row per candidate)
    mixed = vals(eng, "plain", {"suffix": " Final", "a": [" Yes", " the answer is yes"], "b": " No"})
    assert all(np.isfinite(mixed))


# ------------------------------------------------------------------ 4. probe
def test_probe_metric_equals_dir_project(eng):
    m = {"probe": "rnd", "layer": 1, "pos": "decision"}
    got = vals(eng, "cells", m)
    names = [i["ctx"] for i in eng.datasets["cells"]["items"]]
    want = eng.op_dir_project("rnd", names, 1)
    assert got == pytest.approx([want[n] for n in names], abs=1e-5)
    assert vals(eng, "plain", {"probe": "rnd", "layer": 2, "pos": "all"}) == pytest.approx(
        [eng._eval_metric(eng.ctx[i["ctx"]], {"probe": "rnd", "layer": 2, "pos": "all"}, [[]])[0] for i in eng.datasets["plain"]["items"]], abs=1e-6)
    r = eng.op_dataset_eval("cells", metric=m, n_boot=10)
    assert r["metric"]["kind"] == "probe" and r["n_defined"] == 12


# ------------------------------------------------------------------ 5. repeat
def _brute(ids, n):
    p = len(ids) - 1
    key = ids[p - n + 1: p + 1]
    return [q for q in range(n - 1, p) if ids[q - n + 1: q + 1] == key]


def test_repeat_metric(eng):
    texts = ["Words: red green blue yellow orange. Again: red green blue",
             "List: red green blue yellow. Then: red green blue orange. Once more: red green blue",
             "The quick brown fox jumps over the lazy dog today"]
    eng.op_dataset_add("rep", items=texts, metric={"kind": "repeat", "n": 3})
    ids = [[int(t) for t in eng.ctx[f"rep_{i}"]["ids"]] for i in range(3)]
    qs = [_brute(x, 3) for x in ids]
    assert len(qs[0]) == 1 and len(qs[1]) == 2 and qs[2] == []
    v, ex = eng._ds_values("rep")
    for i in (0, 1):
        p = len(ids[i]) - 1
        lp = eng._forward([ids[i]], [[]], lp_pos=[[p]])[0][0][0]
        assert v[i] == pytest.approx(float(lp[ids[i][qs[i][-1] + 1]]), abs=1e-6)  # mode last = the most recent occurrence
        assert ex["top_is_repeat"][i] in (True, False)
    assert v[2] is None and 2 in ex["reasons"]
    # mode any: logsumexp over the distinct continuations
    va = eng._ds_values("rep", {"kind": "repeat", "n": 3, "mode": "any"})[0]
    p = len(ids[1]) - 1
    lp = eng._forward([ids[1]], [[]], lp_pos=[[p]])[0][0][0]
    conts = {ids[1][q + 1] for q in qs[1]}
    assert len(conts) == 2 and va[1] == pytest.approx(float(torch.logsumexp(lp[sorted(conts)], 0)), abs=1e-6)
    assert va[0] == pytest.approx(v[0], abs=1e-6)
    r = eng.op_dataset_eval("rep", n_boot=10)
    assert r["n"] == 3 and r["n_defined"] == 2 and list(r["skipped"]) == ["2"] and r["extra"]["n_no_occurrence"] == 1
    assert 0.0 <= r["extra"]["top_is_repeat_frac"] <= 1.0
    assert [row[0] for row in r["per_item"]] == [0, 1]
    # error cases: several positions, n larger than the position
    with pytest.raises(Exception, match="single readout position"):
        eng._ds_values("rep", {"kind": "repeat", "n": 3, "pos": "all"})
    with pytest.raises(Exception, match="needs a readout position"):
        eng._ds_values("rep", {"kind": "repeat", "n": 500})
    eng.op_dataset_drop("rep")


# ------------------------------------------------------------------ 6. dataset_eval statistics
def test_dataset_eval_ci_and_determinism(eng):
    r = eng.op_dataset_eval("plain", n_boot=40)
    x = np.array(vals(eng, "plain"))
    assert r["n"] == r["n_defined"] == 6 and r["mean"] == pytest.approx(x.mean(), abs=1e-9) and r["sd"] == pytest.approx(x.std(ddof=1))
    assert r["frac_positive"] == pytest.approx((x > 0).mean()) and len(r["ci95"]) == 2 and r["ci95"][0] <= r["ci95"][1]
    assert eng.op_dataset_eval("plain", n_boot=40)["ci95"] == r["ci95"]
    assert np.load(r["array"]).tolist() == pytest.approx(x.tolist())
    assert [row[3] for row in r["per_item"]] == pytest.approx(x.tolist())
    eng.op_dataset_add("one", items=TEXTS[:3], metric=YN, prefix="one")
    assert eng.op_dataset_eval("one", n_boot=40)["ci95"] is not None  # three groups ("0", "1", "2")
    eng.op_dataset_add("single", items=[{"text": t, "group": "same"} for t in TEXTS[:3]], metric=YN)
    assert eng.op_dataset_eval("single", n_boot=40)["ci95"] is None
    eng.op_dataset_drop("one"), eng.op_dataset_drop("single")
    # metric argument: registry names (one equal to the baked contexts' own readout), mixed per-item kinds
    eng.op_metric_add("yn_set", {"suffix": " Final", "a": [" Yes", " yes"], "b": " No"})
    eng.op_metric_add("yn_baked", {"suffix": "", "a": " Yes", "b": " No"})
    assert eng.op_dataset_eval("plain", metric="yn_set", n_boot=5)["metric"]["a"] == [" Yes", " yes"]
    assert eng.op_dataset_eval("cells", metric="yn_baked", n_boot=5)["mean"] == pytest.approx(eng.op_dataset_eval("cells", n_boot=5)["mean"])
    eng.metrics.pop("yn_baked")
    eng.op_dataset_add("mix", items=[{"text": TEXTS[0], "metric": YN}, {"text": TEXTS[1], "metric": {"probe": "rnd", "layer": 1}}, TEXTS[2]],
                       metric={"kind": "repeat", "n": 2})
    r = eng.op_dataset_eval("mix", n_boot=5)
    assert r["metric"] == "mixed" and r["n"] == 3
    eng.op_dataset_drop("mix")
    eng.metrics.pop("yn_set")


# ------------------------------------------------------------------ gate
def begin_scale(eng, name="g", factor=0.0, head=1):
    eng.op_edit_begin(name)
    eng.op_edit_apply(name, "scale", O17, head=head, factor=factor)


def gate(eng, name, **kw):
    kw = {"neutral": False, "capability": False, "generate": False, "n_boot": 20, **kw}
    return eng.op_edit_eval(name, kw.pop("dataset", ["plain", "cells"]), **kw)


def test_gate_zero_edit_is_exactly_zero(eng):
    s0 = snap(eng)
    eng.op_edit_begin("z")
    assert eng.op_edit_apply("z", "scale", O17, head=1, factor=1.0)["fro"] == 0.0
    r = eng.op_edit_eval("z", ["plain", "chats", "cells"], control="random", thresholds={"min_target": 0.0, "max_kl": 0.0, "max_capability_drop": 0.0},
                                 gen_tokens=6, n_boot=20)
    assert r["verdict"]["decision"] == "keep", r["verdict"]
    for ds, b in r["target"].items():
        assert b["delta"]["value"] == 0.0 and all(row[5] == 0.0 for row in b["delta"]["per_item"]) and b["base"] == b["edited"]
        assert b["control"]["ratio"] == 0.0 and b["control"]["edits"] == [0.0] and b["n_defined"] == b["n"]
    assert r["verdict"]["thresholds"] == {"min_target": 0.0, "max_kl": 0.0, "max_capability_drop": 0.0}
    eng.op_edit_rollback("z")
    assert same(eng, s0)


def test_gate_equals_primitives_and_restores_weights(eng):
    s0 = snap(eng)
    begin_scale(eng)
    s1 = snap(eng)
    assert not same(eng, s0)
    for control in (None, "random"):
        r = gate(eng, "g", control=control)
        assert same(eng, s1)  # edited weights are back, bit-exactly
    after = {d: eng.op_dataset_eval(d, n_boot=20) for d in ("plain", "cells")}
    for d in after:
        assert r["target"][d]["edited"]["mean"] == pytest.approx(after[d]["mean"], abs=1e-6)
        assert r["target"][d]["edited"]["ci95"] == after[d]["ci95"]  # same groups, bootstrap seed and n_boot
        assert r["target"][d]["delta"]["value"] == pytest.approx(r["target"][d]["edited"]["mean"] - r["target"][d]["base"]["mean"], abs=1e-9)
    assert abs(r["target"]["plain"]["delta"]["value"]) > 1e-7  # the edit does something on the mock
    eng.op_edit_rollback("g")
    assert same(eng, s0)
    for d in after:
        assert r["target"][d]["base"]["mean"] == pytest.approx(eng.op_dataset_eval(d, n_boot=20)["mean"], abs=1e-6)
    # per-item rows are the paired numbers
    rows = r["target"]["plain"]["delta"]["per_item"]
    base = vals(eng, "plain")
    assert [row[3] for row in rows] == pytest.approx(base, abs=1e-6)
    assert [row[5] for row in rows] == pytest.approx([row[4] - row[3] for row in rows], abs=1e-9)
    assert 0.0 <= r["target"]["plain"]["delta"]["frac_up"] <= 1.0


def test_gate_random_control(eng):
    s0 = snap(eng)
    begin_scale(eng)
    s = eng._edit
    r = gate(eng, "g", control="random", thresholds={"min_control_ratio": 0.0}, dataset=["plain"])
    b = r["target"]["plain"]
    assert b["control"]["edits"] == pytest.approx([e["fro"] for e in s["edits"]], rel=1e-5)
    d, c = b["delta"]["value"], b["control"]["delta"]["value"]
    assert b["control"]["ratio"] == pytest.approx(abs(d) / max(abs(c), 1e-9)) and "ci95" in b["control"]["delta"]
    assert [c_["check"] for c_ in r["verdict"]["checks"]] == ["control ratio [plain]"] and r["verdict"]["decision"] == "keep"
    # the control equals applying the same diffs by hand on top of the base weights
    from interpctl.ops_edit import _apply_diff

    diffs = eng._ds_control_diffs(s, 0)
    with eng._at_base(s):
        P = eng._params()
        for dd in diffs:
            _apply_diff(P[dd["param"]], dd)
        eng.cache.clear()
        hand = eng.op_dataset_eval("plain", n_boot=5)["mean"]
    assert b["control"]["edited"]["mean"] == pytest.approx(hand, abs=1e-6)
    r2 = gate(eng, "g", control="random", control_seed=1, dataset=["plain"])
    assert r2["target"]["plain"]["control"]["edited"]["mean"] != b["control"]["edited"]["mean"]
    # a huge floor on the ratio rejects
    r3 = gate(eng, "g", control="random", thresholds={"min_control_ratio": 1e12}, dataset=["plain"])
    assert r3["verdict"]["decision"] == "reject" and "control ratio" in r3["verdict"]["reasons"][0]
    with pytest.raises(Exception, match="control"):
        gate(eng, "g", control="nope")
    with pytest.raises(Exception, match="min_control_ratio needs"):
        gate(eng, "g", thresholds={"min_control_ratio": 1.0})
    with pytest.raises(Exception, match="unknown thresholds"):
        gate(eng, "g", thresholds={"max_klx": 1.0})
    with pytest.raises(Exception, match="needs neutral"):
        gate(eng, "g", thresholds={"max_kl": 1.0})
    eng.op_edit_rollback("g")
    assert same(eng, s0)


def test_gate_memo_and_fingerprint(eng):
    begin_scale(eng)
    kw = dict(neutral=True, capability=True, generate=True, gen_tokens=6, dataset=["plain"])
    r1 = gate(eng, "g", fresh_base=True, **kw)
    assert r1["base_reused"] == []
    r2 = gate(eng, "g", **kw)
    assert {"dataset:plain", "capability", "generation"} <= set(r2["base_reused"])
    assert r2["target"]["plain"]["delta"]["value"] == r1["target"]["plain"]["delta"]["value"] and r2["specificity"] == r1["specificity"]
    assert gate(eng, "g", fresh_base=True, **kw)["base_reused"] == []
    # capability / generation do not depend on the dataset: a gate call on another dataset reuses them
    r3 = eng.op_edit_eval("g", "chats", neutral=False, gen_tokens=6, n_boot=10)
    assert {"capability", "generation"} <= set(r3["base_reused"])
    # probe vectors enter the fingerprint by value; metrics by content
    eng.op_dir_save("pv", torch.randn(eng.d, generator=torch.Generator().manual_seed(1)).tolist())
    pm = {"probe": "pv", "layer": 1}
    f1 = eng._ds_fp("plain", pm)
    gate(eng, "g", metric=pm, dataset=["plain"], fresh_base=True)
    assert "dataset:plain" in gate(eng, "g", metric=pm, dataset=["plain"])["base_reused"]
    eng.op_dir_save("pv", torch.randn(eng.d, generator=torch.Generator().manual_seed(2)).tolist())
    assert eng._ds_fp("plain", pm) != f1
    assert "dataset:plain" not in gate(eng, "g", metric=pm, dataset=["plain"])["base_reused"]
    assert eng._ds_fp("plain", YN) != eng._ds_fp("plain", dict(YN, a=" yes")) and eng._ds_fp("plain", YN) == eng._ds_fp("plain", dict(YN))
    eng.op_edit_rollback("g")


def test_gate_also_and_skipped(eng):
    eng.op_dataset_add("rep2", items=["Words: red green blue yellow orange. Again: red green blue", "List: red green blue yellow. Then: red green blue",
                                      "No repeats in this sentence at all, honestly", "Again red green blue pink. Later red green blue"],
                       metric={"kind": "repeat", "n": 3})
    begin_scale(eng)
    r = gate(eng, "g", dataset=["rep2"], also=[{"dataset": "plain", "metric": None}, {"dataset": "cells", "metric": {"suffix": "", "a": " Yes", "b": " No"}}], control="random")
    b = r["target"]["rep2"]
    assert b["n"] == 4 and b["n_defined"] == 3 and list(b["skipped"]) == ["2"] and len(b["delta"]["per_item"]) == 3
    assert [a["dataset"] for a in r["also"]] == ["plain", "cells"] and all("control" not in a for a in r["also"])
    assert r["verdict"]["decision"] == "report_only"
    # too few defined items
    eng.op_dataset_add("rep3", items=["Nothing repeats here", "Nor here at all", "Words red green blue. red green blue"], metric={"kind": "repeat", "n": 3})
    with pytest.raises(Exception, match="defined items"):
        gate(eng, "g", dataset=["rep3"])
    eng.op_edit_rollback("g")
    for d in ("rep2", "rep3"):
        eng.op_dataset_drop(d)


def test_gate_verdicts_keep_reject_auto(eng):
    s0 = snap(eng)
    # keep -> edit_keep works
    eng.op_edit_begin("v")
    eng.op_edit_apply("v", "scale", O17, head=1, factor=1.0)
    r = gate(eng, "v", thresholds={"min_target": 0.0, "target_ci_excludes_zero": False})
    assert r["verdict"]["decision"] == "keep" and eng._edit["last_eval"]["datasets"] == ["plain", "cells"]
    assert eng.op_edit_keep("v")["kept"] is True
    eng.op_edit_apply("v", "scale", O17, head=1, factor=0.0)  # a new edit makes the eval stale
    with pytest.raises(Exception, match="no edit_eval covers"):
        eng.op_edit_keep("v")
    # reject -> edit_keep refuses
    r = gate(eng, "v", thresholds={"min_target": 1e6}, target_sign=1)
    assert r["verdict"]["decision"] == "reject" and r["verdict"]["reasons"]
    with pytest.raises(Exception, match="reject"):
        eng.op_edit_keep("v")
    r = gate(eng, "v", thresholds={"target_ci_excludes_zero": True, "min_target": -1e6}, target_sign=-1)
    assert {c["check"].split(" [")[0] for c in r["verdict"]["checks"]} == {"target delta x-1", "target CI excludes 0"}
    # auto: reject rolls back, keep keeps
    r = gate(eng, "v", thresholds={"min_target": 1e6}, auto=True)
    assert r["auto"]["action"] == "rollback" and r["auto"]["bit_exact_base"] and eng._edit is None and same(eng, s0)
    eng.op_edit_begin("v2")
    eng.op_edit_apply("v2", "scale", O17, head=1, factor=1.0)
    r = gate(eng, "v2", thresholds={"min_target": 0.0}, auto=True)
    assert r["auto"]["action"] == "keep" and eng._edit["kept"] is True
    eng.op_edit_rollback("v2")
    # refusals: no session, wrong name, legacy edits, bad target_sign
    with pytest.raises(Exception, match="no edit session"):
        gate(eng, "v2")
    eng.op_edit_begin("w")
    with pytest.raises(Exception, match="not 'x'"):
        gate(eng, "x")
    with pytest.raises(Exception, match="target_sign"):
        gate(eng, "w", target_sign=2)
    with pytest.raises(Exception, match="unknown dataset"):
        gate(eng, "w", dataset=["nope"])
    eng.op_edit_rollback("w")


def test_gate_refused_with_legacy_edits(eng):
    eng.op_edit_begin("l")
    eng.orig_weights["fake"] = torch.zeros(1)  # what weights_edit leaves behind
    try:
        with pytest.raises(Exception, match="legacy"):
            gate(eng, "l")
    finally:
        eng.orig_weights.pop("fake")
        eng.op_edit_rollback("l")


# ------------------------------------------------------------------ 12. JSON through Engine.call
def test_engine_call_json_roundtrip(eng):
    c = eng.call
    assert json.dumps(c("metric_add", {"name": "jm", "spec": {"suffix": " Final", "a": [" Yes", " yes"], "b": " No"}}))
    assert json.dumps(c("metric_show", {}))
    assert json.dumps(c("dataset_show", {})) and json.dumps(c("dataset_show", {"name": "plain"})) and json.dumps(c("dataset_show", {"name": "plain", "item": 2}))
    r = c("dataset_eval", {"dataset": "plain", "metric": "jm", "n_boot": 10})
    assert json.loads(json.dumps(r))["n"] == 6
    c("edit_begin", {"name": "j"})
    c("edit_apply", {"name": "j", "kind": "scale", "param": O17, "head": 1, "factor": 0.0})
    r = c("edit_eval", {"name": "j", "dataset": ["plain", "cells"], "metric": None, "control": "random", "also": [{"dataset": "chats", "metric": None}],
                                "thresholds": {"min_target": -100.0, "max_kl": 100.0, "max_capability_drop": 1.0, "min_control_ratio": 0.0},
                                "gen_tokens": 6, "n_boot": 10})
    assert json.loads(json.dumps(r))["verdict"]["decision"] == "keep" and r["target"]["plain"]["delta"]["ci95"] is not None
    c("edit_rollback", {"name": "j"})
    c("dataset_add", {"name": "jd", "items": ["a b c. Answer:", "d e f. Answer:"], "chat": True, "metric": "jm"})
    assert "<|im_start|>user" in eng.ctx["jd_0"]["text"]
    assert json.dumps(c("dataset_drop", {"name": "jd"}))
    eng.metrics.pop("jm")
    assert "edit_eval_generic" not in eng.ops_help() and "min_control_ratio" in eng.ops_help()["edit_eval"]
