"""Edit sessions and the edit-and-verify gate on the random tiny Qwen3 (CPU): exact diffs, bit-exact rollback, export/import
reproduction (fp32 and bf16), cache invalidation, zero-magnitude edits, planted identities for every edit kind, and
edit_eval == dataset_eval / direct per-item metrics / direct KL / direct capability scoring. Ops are called directly (Engine.call rounds to 4 decimals
and the mock model's differences are ~1e-4)."""

import numpy as np
import pytest
import torch

from interpctl._util import MOCK_MODEL
from ._ctx import CELLS, two_by_two

O17 = "model.layers.2.self_attn.o_proj.weight"  # layer 2 stands in for L17 on the 4-layer mock


def _make(tmp, dtype=None):
    pytest.importorskip("transformers")
    from interpctl.engine import Engine

    try:
        return Engine(MOCK_MODEL, device="cpu", dtype=dtype, workdir=str(tmp))
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")


@pytest.fixture(scope="module")
def eng(tmp_path_factory):
    e = _make(tmp_path_factory.mktemp("lab_gate"))
    two_by_two(e, "a")
    for k, order in enumerate(("obs_then_self", "self_then_obs", "obs_then_self")):  # three held-out 2x2 sets (groups h0..h2)
        two_by_two(e, f"h{k}", order=order, gap=k)
    e.op_dataset_from_contexts("held", HELD, groups=[n.split("_")[0] for n in HELD])
    return e


HELD = [f"h{k}_{c}" for k in range(3) for c in CELLS]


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


def outputs(eng, ctxs=("a_TT", "a_FT")):
    return [eng._forward([eng.ctx[c]["ids"]], [[]])[0][0].clone() for c in ctxs]


def a_metrics(eng):
    return eng.op_compare([f"a_{c}" for c in CELLS])["metric"]


# ------------------------------------------------------------------ required: rollback, export/import, zero edit, caches
def test_rollback_is_bit_exact_over_all_kinds(eng):
    s0 = snap(eng)
    eng.op_dir_save("rnd", torch.randn(eng.d).tolist())
    eng.op_edit_begin("t")
    eng.op_edit_apply("t", "project_out", O17, head=1, dir="rnd", side="out")
    eng.op_edit_apply("t", "scale", "down_proj", layer=1, rows=[3, 5], factor=0.5)
    eng.op_edit_apply("t", "rank1", "q_proj", layer=0, head=2, u="random", v="random", norm=0.3, seed=1)
    eng.op_edit_apply("t", "set_from", "o_proj", layer=3, head=0, src_param="o_proj", src_layer=2, src_head=1)
    assert not same(eng, s0)
    r = eng.op_edit_rollback("t")
    assert r["closed"] and r["bit_exact_base"] and r["dropped_edits"] == 4
    assert same(eng, s0) and eng._edit is None


def test_rollback_bit_exact_bf16(tmp_path):
    e = _make(tmp_path / "bf", dtype="bfloat16")
    s0 = snap(e)
    e.op_edit_begin("t")
    e.op_edit_apply("t", "scale", O17, head=0, factor=0.37)
    e.op_edit_apply("t", "rank1", "up_proj", layer=1, u="random", v="random", norm=0.2)
    assert not same(e, s0)
    assert e.op_edit_rollback("t")["bit_exact_base"] and same(e, s0)


def test_export_rollback_import_reproduces_outputs(eng, tmp_path):
    if True:
        eng.op_dir_save("rnd", torch.randn(eng.d).tolist())
        eng.op_edit_begin("x")
        eng.op_edit_apply("x", "project_out", O17, head=1, dir="rnd", side="out")
        eng.op_edit_apply("x", "scale", "gate_proj", layer=1, cols=[1, 2, 3], factor=2.0)
        eng.op_edit_apply("x", "rank1", "v_proj", layer=3, head=1, u="random", v="random", norm=0.5, seed=3)
        eng.op_edit_apply("x", "set_from", "down_proj", layer=0, rows="0:8", cols="0:8", src_param="down_proj", src_layer=3,
                          src_rows="8:16", src_cols="8:16", blend=0.5)
        want, edited = outputs(eng), snap(eng)
        ex = eng.op_edit_export("x", str(tmp_path / "ex"))
        assert ex["n_edits"] == 4
        eng.op_edit_rollback("x")
        base_out = outputs(eng)
        assert not torch.equal(base_out[0], want[0])
        r = eng.op_edit_import(str(tmp_path / "ex"))
        assert r["reproduced"] and r["n_edits"] == 4 and not r["warnings"]
        assert all(torch.equal(a, b) for a, b in zip(outputs(eng), want))  # identical outputs
        assert same(eng, edited)  # and identical weights
        assert eng.op_edit_rollback("x")["bit_exact_base"]


def test_export_import_bf16_and_refusals(tmp_path):
    e = _make(tmp_path / "bf2", dtype="bfloat16")
    two_by_two(e, "a")
    e.op_edit_begin("x")
    e.op_edit_apply("x", "project_out", O17, head=1, dir=torch.randn(e.d).tolist(), side="out")
    e.op_edit_apply("x", "scale", "down_proj", layer=1, rows=[1, 2], factor=0.3)
    want, edited = outputs(e), snap(e)
    e.op_edit_export("x", str(tmp_path / "ex"))
    with pytest.raises(Exception, match="exists"):
        e.op_edit_export("x", str(tmp_path / "ex"))
    e.op_edit_rollback("x")
    assert e.op_edit_import(str(tmp_path / "ex"))["reproduced"]
    assert all(torch.equal(a, b) for a, b in zip(outputs(e), want)) and same(e, edited)
    e.op_edit_rollback("x")
    # an fp32 server refuses a bf16 export; importing onto changed base weights is refused; force applies with a warning
    f = _make(tmp_path / "f32")
    with pytest.raises(Exception, match="dtype"):
        f.op_edit_import(str(tmp_path / "ex"))
    e.op_edit_begin("y")
    e.op_edit_apply("y", "scale", "down_proj", layer=1, rows=[1, 2], factor=0.9)
    e.op_edit_export("y", str(tmp_path / "ey"))
    e.op_edit_rollback("y")
    with torch.no_grad():
        dict(e.hf.named_parameters())["model.layers.1.mlp.down_proj.weight"][0, 0] += 1.0
    with pytest.raises(Exception, match="checksum"):
        e.op_edit_import(str(tmp_path / "ey"))
    r = e.op_edit_import(str(tmp_path / "ey"), force=True)
    assert r["warnings"] and not r["reproduced"]


def test_zero_magnitude_edit_is_identity(eng):
    m0 = a_metrics(eng)
    lp0 = outputs(eng)
    eng.op_edit_begin("z")
    for kw in (dict(kind="scale", param=O17, head=1, factor=1.0), dict(kind="rank1", param="up_proj", layer=1, u="random", v="random", alpha=0.0)):
        r = eng.op_edit_apply("z", **kw)
        assert r["fro"] == 0.0 and r["n_changed"] == 0
    assert a_metrics(eng) == m0 and all(torch.equal(a, b) for a, b in zip(outputs(eng), lp0))
    r = eng.op_edit_eval("z", "held", thresholds={"min_target": 0.0, "max_kl": 0.0, "max_capability_drop": 0.0}, n_boot=50)
    assert r["verdict"]["decision"] == "keep", r["verdict"]
    assert all(v["mean_kl"] == 0.0 and v["max_kl"] == 0.0 for v in r["specificity"].values())
    t = r["target"]["held"]
    assert t["delta"]["value"] == 0.0 and all(row[5] == 0.0 for row in t["delta"]["per_item"])
    assert t["base"] == t["edited"]
    c = r["capability"]
    assert c["acc_drop"] == 0 and c["n_lost"] == 0 and c["mean_logp_correct"]["base"] == c["mean_logp_correct"]["edited"]
    assert all(x["same"] for x in r["generation"])


def test_caches_invalidated_by_every_weight_change(eng, tmp_path):
    pre = eng._cached("a_TT", "resid", 3).clone()
    assert eng.cache
    eng.op_edit_begin("c")
    eng.op_edit_apply("c", "scale", "down_proj", layer=1, rows="0:32", factor=3.0)
    assert not eng.cache, "edit_apply must drop the activation caches"
    post = eng._cached("a_TT", "resid", 3)
    fresh = eng._forward([eng.ctx["a_TT"]["ids"]], [[]], capture={"resid": [3]})[1]["resid"][3][0]
    assert not torch.allclose(pre, post, atol=1e-5) and torch.allclose(post, fresh, atol=1e-6)
    # a patch after the edit starts from edited activations: patching a context into itself leaves the edited metric
    eng.op_dir_diffmeans("pr", ["a_TT"], ["a_FT"], layer=3)
    pr = {"probe": "pr", "layer": 3}
    edited = eng.op_patch_sweep(src="a_TT", dst="a_FT", layers=[0], pos=["all"], metric=pr)
    assert abs(edited["recovery"][0][0] - 1) < 1e-3
    assert abs(edited["m_dst"] - eng._eval_metric(eng.ctx["a_FT"], pr, [[]])[0]) < 1e-6
    ed_src = edited["m_src"]
    eng.op_edit_export("c", str(tmp_path / "e"))
    eng.op_edit_rollback("c")
    assert not eng.cache
    eng.op_dir_diffmeans("pr", ["a_TT"], ["a_FT"], layer=3)
    base = eng.op_patch_sweep(src="a_TT", dst="a_FT", layers=[0], pos=["all"], metric=pr)
    assert abs(base["m_src"] - ed_src) > 1e-5  # the same metric reads differently on base weights
    eng._cached("a_TT", "resid", 3)
    assert eng.cache
    eng.op_edit_import(str(tmp_path / "e"))
    assert not eng.cache


# ------------------------------------------------------------------ edit kinds: planted identities
def test_project_out_in_and_out(eng):
    W = dict(eng.hf.named_parameters())[O17]
    eng.op_edit_begin("p")
    v = torch.randn(eng.d)
    eng.op_dir_save("rnd", v.tolist())
    r = eng.op_edit_apply("p", "project_out", O17, head=1, dir="rnd", side="out")
    blk = W[:, eng.hd: 2 * eng.hd]
    assert (v / v.norm()) @ blk @ torch.ones(eng.hd) == pytest.approx(0, abs=1e-5) and (blk.T @ (v / v.norm())).abs().max() < 1e-5
    assert r["shape"] == [eng.d, eng.hd] and r["n_changed"] == eng.d * eng.hd and 0 < r["rel"] < 1
    # untouched columns stay identical to base
    base = eng._edit["base"][O17]
    assert torch.equal(W[:, : eng.hd], base[:, : eng.hd]) and torch.equal(W[:, 2 * eng.hd:], base[:, 2 * eng.hd:])
    z = torch.randn(eng.hd)
    # side='in': the head's z-space direction (length hd) is removed from what the head reads out
    eng.op_edit_apply("p", "project_out", O17, head=3, dir=z.tolist(), side="in")
    zh = z / z.norm()
    assert (W[:, 3 * eng.hd: 4 * eng.hd] @ zh).abs().max() < 1e-5
    with pytest.raises(Exception, match="length"):
        eng.op_edit_apply("p", "project_out", O17, head=3, dir="rnd", side="in")


def test_head_dir_matches_manual_head_output_and_projecting_it_out(eng):
    """edit_head_dir: resid-space direction = W_O slice @ (mean z diff), computed from a fresh forward; after project_out
    side='out' on that head's columns the head can no longer write along it."""
    h, ids = 1, {c: eng.ctx[c]["ids"] for c in ("a_TT", "a_FT")}
    zt = eng._forward([ids["a_TT"]], [[]], capture={"head": [2]})[1]["head"][2][0, -1, h]
    zf = eng._forward([ids["a_FT"]], [[]], capture={"head": [2]})[1]["head"][2][0, -1, h]
    W = dict(eng.hf.named_parameters())[O17]
    r = eng.op_edit_head_dir("hdir", 2, h, ["a_TT"], ["a_FT"], space="resid")
    assert torch.allclose(eng.dirs["hdir"]["vec"], W[:, 16:32] @ (zt - zf), atol=1e-5) and r["z_norm"] == pytest.approx(float((zt - zf).norm()), rel=1e-4)
    eng.op_edit_head_dir("zdir", 2, h, ["a_TT"], ["a_FT"], space="z")
    assert torch.allclose(eng.dirs["zdir"]["vec"], zt - zf, atol=1e-5) and "vocab" not in eng.op_edit_head_dir("zdir", 2, h, ["a_TT"], ["a_FT"], space="z")
    eng.op_edit_begin("p")
    eng.op_edit_apply("p", "project_out", O17, head=h, dir="hdir", side="out")
    v = eng.dirs["hdir"]["vec"]
    assert (W[:, 16:32].T @ (v / v.norm())).abs().max() < 1e-5
    eng.op_edit_apply("p", "project_out", O17, head=h, dir="zdir", side="in")
    z = eng.dirs["zdir"]["vec"]
    assert (W[:, 16:32] @ (z / z.norm())).abs().max() < 1e-5
    with pytest.raises(Exception, match="space"):
        eng.op_edit_head_dir("bad", 2, 99, ["a_TT"], ["a_FT"])


def test_head_dir_empty_neg_is_the_plain_mean(eng):
    """neg_ctxs=[] registers the mean head output over pos_ctxs (the anchor for a centred rank-1 read), not a difference."""
    h, ids = 1, {c: eng.ctx[c]["ids"] for c in ("a_TT", "a_FT")}
    zt = eng._forward([ids["a_TT"]], [[]], capture={"head": [2]})[1]["head"][2][0, -1, h]
    zf = eng._forward([ids["a_FT"]], [[]], capture={"head": [2]})[1]["head"][2][0, -1, h]
    r = eng.op_edit_head_dir("zmean", 2, h, ["a_TT", "a_FT"], [], space="z")
    assert torch.allclose(eng.dirs["zmean"]["vec"], (zt + zf) / 2, atol=1e-5)
    assert r["z_norm"] == pytest.approx(float(((zt + zf) / 2).norm()), rel=1e-4)
    with pytest.raises(Exception, match="at least one"):
        eng.op_edit_head_dir("none", 2, h, [], [], space="z")


def test_scale_zero_equals_head_ablation(eng):
    iv = [{"kind": "ablate", "site": "head", "layer": 2, "head": 1, "pos": "all"}]
    want = eng.op_run(ctx="a_FT", ivs=iv)["metric_intervened"]
    eng.op_edit_begin("s")
    eng.op_edit_apply("s", "scale", O17, head=1, factor=0.0)
    got = eng.op_run(ctx="a_FT")["metric"]
    assert got == pytest.approx(want, abs=1e-4)
    assert (dict(eng.hf.named_parameters())[O17][:, 16:32] == 0).all()


def test_rank1_and_set_from(eng):
    P = dict(eng.hf.named_parameters())
    W = P["model.layers.1.mlp.up_proj.weight"]
    w0 = W.clone()
    u, v = torch.randn(eng.d * 0 + 128), torch.randn(eng.d)
    eng.op_edit_begin("r")
    r = eng.op_edit_apply("r", "rank1", "up_proj", layer=1, u=u.tolist(), v=v.tolist(), alpha=0.7)
    assert torch.allclose(W - w0, 0.7 * torch.outer(u, v), atol=1e-6) and r["fro"] == pytest.approx(0.7 * float(u.norm() * v.norm()), rel=1e-5)
    r = eng.op_edit_apply("r", "rank1", "up_proj", layer=1, u="random", v="random", norm=0.25, seed=5)
    assert r["fro"] == pytest.approx(0.25, rel=1e-4)
    # set_from copies (blend 1) another slice exactly; blend 0.5 moves halfway
    A, Bq = P["model.layers.3.self_attn.o_proj.weight"], P[O17]
    eng.op_edit_apply("r", "set_from", "o_proj", layer=3, head=0, src_param=O17, src_head=2)
    assert torch.allclose(A[:, :16], Bq[:, 32:48], atol=1e-6)
    a1 = A[:, 16:32].clone()
    eng.op_edit_apply("r", "set_from", "o_proj", layer=3, head=1, src_param=O17, src_head=2, blend=0.5)
    assert torch.allclose(A[:, 16:32], 0.5 * (a1 + Bq[:, 32:48]), atol=1e-6)
    with pytest.raises(Exception, match="source region"):
        eng.op_edit_apply("r", "set_from", "o_proj", layer=3, head=1, src_param=O17, src_cols="0:5")
    # k/v heads index KV heads (2 on the mock)
    eng.op_edit_apply("r", "scale", "v_proj", layer=0, head=1, factor=2.0)
    with pytest.raises(Exception, match="head index"):
        eng.op_edit_apply("r", "scale", "v_proj", layer=0, head=2, factor=2.0)


def test_edits_compose_and_diff_replays(eng):
    """Stored diffs replay to the same weights: rolling back to k edits equals applying only the first k."""
    eng.op_dir_save("rnd", torch.randn(eng.d).tolist())
    eng.op_edit_begin("k")
    eng.op_edit_apply("k", "scale", O17, head=1, factor=0.5)
    s1 = snap(eng)
    eng.op_edit_apply("k", "project_out", O17, head=1, dir="rnd", side="out")  # acts on the already scaled block
    eng.op_edit_apply("k", "scale", "down_proj", layer=1, rows=[2], factor=3.0)
    r = eng.op_edit_rollback("k", to_edit=1)
    assert not r["closed"] and r["remaining_edits"] == 1 and eng.op_edit_status("k")["session"] == "k"
    assert same(eng, s1) and len(eng._edit["edits"]) == 1


# ------------------------------------------------------------------ guards
def test_guards(eng):
    with pytest.raises(Exception, match="no edit session"):
        eng.op_edit_apply("g", "scale", O17, head=0, factor=0.0)
    eng.op_edit_begin("g")
    with pytest.raises(Exception, match="still active"):
        eng.op_edit_begin("h")
    with pytest.raises(Exception, match="not 'h'"):
        eng.op_edit_apply("h", "scale", O17, head=0, factor=0.0)
    for bad in (dict(kind="scale", param=O17, head=0), dict(kind="nope", param=O17, factor=1.0), dict(kind="scale", param="nope.weight", factor=1.0),
                dict(kind="scale", param="o_proj", factor=1.0), dict(kind="scale", param=O17, head=9, factor=1.0),
                dict(kind="scale", param=O17, head=0, cols="0:4", factor=1.0), dict(kind="scale", param=O17, rows=[10 ** 6], factor=1.0)):
        with pytest.raises(Exception):
            eng.op_edit_apply("g", **bad)
    eng.op_edit_rollback("g")
    s0 = snap(eng)
    eng.op_weights_edit(param="model.layers.1.mlp.down_proj.weight", op="scale", index=[0], factor=0.0)
    with pytest.raises(Exception, match="weights_reset"):
        eng.op_edit_begin("legacy")
    eng.op_weights_reset()
    assert same(eng, s0)
    eng.op_edit_begin("legacy")
    eng.op_weights_edit(param="model.layers.1.mlp.down_proj.weight", op="scale", index=[0], factor=0.0)
    with pytest.raises(Exception, match="weights_reset"):
        eng.op_edit_apply("legacy", "scale", O17, head=0, factor=0.0)
    eng.op_weights_reset()
    eng.op_edit_rollback("legacy")


def test_engine_call_runs_the_ops_in_inference_mode(eng, tmp_path):
    """Through Engine.call (what the server uses): begin/apply/status/export/rollback and a small eval return JSON."""
    eng.call("edit_begin", {"name": "j"})
    r = eng.call("edit_apply", {"name": "j", "kind": "scale", "param": O17, "head": 1, "factor": 0.0})
    assert r["n_edits"] == 1
    eng.call("edit_export", {"name": "j", "path": str(tmp_path / "j")})
    assert eng.call("edit_status", {})["edits"][0]["kind"] == "scale"
    ev = eng.call("edit_eval", {"name": "j", "dataset": "held", "generate": False, "n_boot": 20,
                                "thresholds": {"min_target": 1e9}})
    assert ev["verdict"]["decision"] == "reject"
    import json

    ev = eng.call("edit_eval", {"name": "j", "dataset": "held", "n_boot": 20, "control": "random",
                                "thresholds": {"min_target": -1e9, "max_kl": 1.0, "max_capability_drop": 1.0, "target_ci_excludes_zero": True}})
    json.dumps(ev)  # every number/bool in the result must be plain JSON
    assert eng.call("edit_rollback", {"name": "j"})["bit_exact_base"]
    assert eng.call("edit_import", {"path": str(tmp_path / "j")})["reproduced"]
    eng.call("edit_rollback", {"name": "j"})


# ------------------------------------------------------------------ the gate: identities with the primitives it is built on
def test_eval_target_equals_dataset_eval_before_and_after(eng):
    before = eng.op_dataset_eval("held", n_boot=50)
    eng.op_edit_begin("e")
    eng.op_edit_apply("e", "scale", "down_proj", layer=1, rows="0:40", factor=4.0)
    eng.op_edit_apply("e", "scale", O17, head=1, factor=0.0)
    after = eng.op_dataset_eval("held", n_boot=50)
    ev = eng.op_edit_eval("e", "held", generate=False, neutral=False, capability=False, n_boot=50)
    vb, va = ([r[3] for r in x["per_item"]] for x in (before, after))
    assert not np.allclose(vb, va, atol=1e-6)  # the edit did something
    t = ev["target"]["held"]
    assert t["n"] == t["n_defined"] == len(HELD)
    assert t["base"]["mean"] == pytest.approx(before["mean"], abs=1e-9) and t["edited"]["mean"] == pytest.approx(after["mean"], abs=1e-9)
    assert t["delta"]["value"] == pytest.approx(after["mean"] - before["mean"], abs=1e-9)
    assert [r[3] for r in t["delta"]["per_item"]] == pytest.approx(vb, abs=1e-9)
    assert [r[4] for r in t["delta"]["per_item"]] == pytest.approx(va, abs=1e-9)
    ci = t["delta"]["ci95"]
    assert ci is not None and ci[0] <= t["delta"]["value"] <= ci[1]
    # the edit left the engine in the edited state and the base measurement did not leak
    assert eng.op_dataset_eval("held", n_boot=50)["per_item"] == after["per_item"]


def test_eval_item_deltas_match_direct_metrics(eng):
    """Per-item deltas: edited - base of each context's own metric, recomputed by hand with op_compare (one row per forward;
    the gate batches 8 right-padded rows, so the two agree to float32 batching noise, not bit-exactly)."""
    b = eng.op_compare(HELD)["metric"]
    eng.op_edit_begin("e")
    eng.op_edit_apply("e", "scale", "down_proj", layer=1, rows="0:40", factor=4.0)
    a = eng.op_compare(HELD)["metric"]
    ev = eng.op_edit_eval("e", "held", generate=False, neutral=False, capability=False, n_boot=20)
    rows = ev["target"]["held"]["delta"]["per_item"]
    assert [r[1] for r in rows] == HELD and [r[2] for r in rows] == [n.split("_")[0] for n in HELD]
    for _i, ctx, _g, base, edited, d in rows:
        assert base == pytest.approx(b[ctx], abs=1e-5) and edited == pytest.approx(a[ctx], abs=1e-5)
        assert d == pytest.approx(edited - base, abs=1e-12) and d == pytest.approx(a[ctx] - b[ctx], abs=2e-5)
    assert any(r[5] != 0 for r in rows)


def test_eval_kl_matches_direct_computation(eng):
    from interpctl import ops_edit as oe

    ids = eng._enc(oe.NEUTRAL[0])
    lb = eng._forward([ids], [[]], lp_pos=[list(range(len(ids)))])[0][0]
    eng.op_edit_begin("k")
    eng.op_edit_apply("k", "scale", "down_proj", layer=3, rows="0:64", factor=5.0)
    le = eng._forward([ids], [[]], lp_pos=[list(range(len(ids)))])[0][0]
    want = float((lb.exp() * (lb - le)).sum(-1).mean())
    ev = eng.op_edit_eval("k", "held", generate=False, capability=False)
    assert want > 0 and ev["specificity"]["neutral"]["per_text"][0] == pytest.approx(want, rel=1e-5)
    assert ev["specificity"]["neutral"]["n_tokens"] == sum(len(eng._enc(t)) for t in oe.NEUTRAL)
    assert set(ev["specificity"]) == {"neutral", "chat", "agent"} and set(ev["target"]) == {"held"}


def test_capability_scoring_matches_direct_and_manual_accuracy(eng):
    from interpctl import ops_edit as oe

    assert len(oe.CAPABILITY) == 40 and len(oe.NEUTRAL) + len(oe.CHAT) + len(oe.AGENT) == 20
    assert all(len(o) == 4 and len(set(o)) == 4 for _, _, o in oe.CAPABILITY)

    def direct(k):  # score item k option by option, one forward each
        _, prompt, opts = oe.CAPABILITY[k]
        base, out = eng._enc(prompt), []
        for o in opts:
            t = eng._enc(o)
            lp = eng._forward([base + t], [[]], lp_pos=[list(range(len(base) - 1, len(base) - 1 + len(t)))])[0][0]
            out.append(float(sum(lp[i, x] for i, x in enumerate(t))))
        return out
    got = eng._capability()["scores"]
    assert all(np.allclose(got[k], direct(k), atol=1e-4) for k in (0, 17, 29, 39))
    base_acc = np.mean([np.argmax(g) == 0 for g in got])
    eng.op_edit_begin("cap")
    eng.op_edit_apply("cap", "scale", "down_proj", layer=3, rows="0:64", factor=-20.0)
    ed = eng._capability()["scores"]
    ev = eng.op_edit_eval("cap", "held", generate=False, neutral=False)
    c = ev["capability"]
    assert c["base_acc"] == pytest.approx(base_acc) and c["edited_acc"] == pytest.approx(np.mean([np.argmax(g) == 0 for g in ed]))
    assert c["acc_drop"] == pytest.approx(c["base_acc"] - c["edited_acc"]) and c["n_items"] == 40
    assert c["n_lost"] - c["n_gained"] == pytest.approx(round(40 * c["acc_drop"]))
    assert c["mean_logp_correct"]["edited"] != c["mean_logp_correct"]["base"]
    assert c["by_category"]["arith"]["n"] == 12 and c["by_category"]["alf"]["n"] == 8


# ------------------------------------------------------------------ verdicts
def test_verdict_keep_reject_auto_and_keep_guard(eng):
    s0 = snap(eng)
    eng.op_edit_begin("v")
    eng.op_edit_apply("v", "scale", O17, head=1, factor=0.0)
    ev = eng.op_edit_eval("v", "held", generate=False, thresholds={"min_target": 1e6}, n_boot=20)
    assert ev["verdict"]["decision"] == "reject" and ev["verdict"]["reasons"]
    with pytest.raises(Exception, match="reject"):
        eng.op_edit_keep("v")
    ev = eng.op_edit_eval("v", "held", generate=False, thresholds={"min_target": -1e6, "max_kl": 10.0, "max_capability_drop": 1.0,
                                                                  "target_ci_excludes_zero": False}, n_boot=20)
    assert ev["verdict"]["decision"] == "keep" and not ev["verdict"]["reasons"]
    assert eng.op_edit_keep("v")["kept"]
    eng.op_edit_apply("v", "scale", O17, head=2, factor=0.0)  # a new edit makes the eval stale
    with pytest.raises(Exception, match="no edit_eval covers"):
        eng.op_edit_keep("v")
    assert eng.op_edit_keep("v", force=True)["kept"]
    # a tight KL cap rejects, auto rolls back
    ev = eng.op_edit_eval("v", "held", generate=False, capability=False, thresholds={"max_kl": 0.0}, auto=True, n_boot=20)
    assert ev["verdict"]["decision"] == "reject" and ev["auto"]["action"] == "rollback" and ev["auto"]["bit_exact_base"]
    assert eng._edit is None and same(eng, s0)
    # no thresholds: report only; auto does nothing
    eng.op_edit_begin("v2")
    eng.op_edit_apply("v2", "scale", O17, head=1, factor=0.0)
    ev = eng.op_edit_eval("v2", "held", generate=False, auto=True, n_boot=20)
    assert ev["verdict"]["decision"] == "report_only" and "auto" not in ev and eng._edit is not None
    with pytest.raises(Exception, match="unknown thresholds"):
        eng.op_edit_eval("v2", "held", thresholds={"max_kl_typo": 1})
    with pytest.raises(Exception, match="needs control='random'"):
        eng.op_edit_eval("v2", "held", thresholds={"min_control_ratio": 1.0})
    with pytest.raises(Exception, match="needs neutral=true"):
        eng.op_edit_eval("v2", "held", thresholds={"max_kl": 1.0}, neutral=False)
    with pytest.raises(Exception, match="unknown dataset"):
        eng.op_edit_eval("v2", "nope")


def test_target_sign_and_ci_check(eng):
    eng.op_edit_begin("sg")
    eng.op_edit_apply("sg", "scale", "down_proj", layer=1, rows="0:40", factor=4.0)
    ev = eng.op_edit_eval("sg", "held", generate=False, neutral=False, capability=False, thresholds={"min_target": -1e6}, n_boot=20)
    assert ev["verdict"]["decision"] == "keep" and [c["check"] for c in ev["verdict"]["checks"]] == ["target delta x1 [held]"]
    d = ev["target"]["held"]["delta"]["value"]
    for sign in (1, -1):
        ev = eng.op_edit_eval("sg", "held", generate=False, neutral=False, capability=False, target_sign=sign,
                              thresholds={"min_target": 0.0}, n_boot=20)
        assert (ev["verdict"]["decision"] == "keep") == (sign * d >= 0)
        assert ev["verdict"]["checks"][0]["value"] == pytest.approx(sign * d)
    ev = eng.op_edit_eval("sg", "held", generate=False, neutral=False, capability=False,
                          thresholds={"min_target": -1e6, "target_ci_excludes_zero": True}, n_boot=20)
    c = next(c for c in ev["verdict"]["checks"] if c["check"].startswith("target CI"))
    ci = ev["target"]["held"]["delta"]["ci95"]
    assert c["value"] == ci and c["pass"] == (ci[0] > 0)
    with pytest.raises(Exception, match="target_sign"):
        eng.op_edit_eval("sg", "held", target_sign=2)


def test_status_and_summary(eng):
    assert eng.op_edit_status()["session"] is None
    eng.op_edit_begin("st", note="hello")
    eng.op_edit_apply("st", "scale", O17, head=1, factor=0.0, note="zero the head")
    s = eng.op_edit_status("st")
    assert s["session"] == "st" and s["touched"] == [O17] and s["weights_differ_from_base"] == [O17]
    assert s["edits"][0]["note"] == "zero the head" and s["edits"][0]["rel"] == pytest.approx(1.0, rel=1e-5)
    eng.op_edit_rollback("st")
    assert eng.op_edit_status()["session"] is None


def test_base_measurements_are_reused_across_evals(eng):
    eng.op_edit_begin("m")
    eng.op_edit_apply("m", "scale", "down_proj", layer=1, rows="0:40", factor=4.0)
    ev1 = eng.op_edit_eval("m", "held", generate=False, n_boot=20)
    n0 = eng.n_forward
    ev2 = eng.op_edit_eval("m", "held", generate=False, n_boot=20)
    n_reuse = eng.n_forward - n0
    assert ev1["base_reused"] == [] or set(ev1["base_reused"]) <= {"dataset:held", "capability"}  # module-scoped engine: an earlier test may have filled it
    assert set(ev2["base_reused"]) == {"dataset:held", "capability"}
    for k in ("capability", "specificity"):
        assert ev2[k] == ev1[k]
    t1, t2 = (ev["target"]["held"] for ev in (ev1, ev2))
    assert t1["base"] == t2["base"] and t1["edited"] == t2["edited"] and t1["delta"]["per_item"] == t2["delta"]["per_item"]
    n0 = eng.n_forward
    ev3 = eng.op_edit_eval("m", "held", generate=False, n_boot=20, fresh_base=True)
    assert eng.n_forward - n0 > n_reuse and ev3["base_reused"] == [] and ev3["target"]["held"]["base"] == t1["base"]
    # a different edit changes the edited side only
    eng.op_edit_apply("m", "scale", "down_proj", layer=2, rows="0:40", factor=4.0)
    ev4 = eng.op_edit_eval("m", "held", generate=False, n_boot=20)
    t4 = ev4["target"]["held"]
    assert t1["base"] == t4["base"] and t1["edited"] != t4["edited"]


# ------------------------------------------------------------------ base memo staleness (reviewer must_fix)
def _zero_edit(eng, name):
    eng.op_edit_begin(name)
    eng.op_edit_apply(name, "scale", "down_proj", layer=1, rows="0:8", factor=1.0)  # exactly zero change: every paired delta must be 0


def _all_deltas_zero(ev):
    return all(b["delta"]["value"] == 0 and all(r[5] == 0 for r in b["delta"]["per_item"]) for b in ev["target"].values())


def test_base_memo_follows_reregistered_probe_direction(eng):
    _zero_edit(eng, "z")
    eng.op_dir_save("pr", torch.randn(eng.d).tolist())
    m = {"probe": "pr", "layer": 3}
    ev1 = eng.op_edit_eval("z", "held", metric=m, neutral=False, capability=False, generate=False, n_boot=10)
    assert _all_deltas_zero(ev1)
    eng.op_dir_save("pr", torch.randn(eng.d).tolist())  # same name, different vector
    ev2 = eng.op_edit_eval("z", "held", metric=m, neutral=False, capability=False, generate=False, n_boot=10)
    assert "dataset:held" not in ev2["base_reused"] and _all_deltas_zero(ev2)
    assert ev2["target"]["held"]["base"] != ev1["target"]["held"]["base"]  # the new probe gives different numbers
    ev3 = eng.op_edit_eval("z", "held", metric=m, neutral=False, capability=False, generate=False, n_boot=10)
    assert ev3["base_reused"] == ["dataset:held"] and ev3["target"]["held"]["base"] == ev2["target"]["held"]["base"]  # unchanged inputs still reuse


def test_base_memo_follows_dataset_context_changes(eng):
    _zero_edit(eng, "z")
    ev1 = eng.op_edit_eval("z", "held", neutral=False, capability=False, generate=False, n_boot=10)
    assert _all_deltas_zero(ev1)
    for field, change in (("ids", lambda c: c["ids"][:-1] + [(int(c["ids"][-1]) + 1) % 1000]),
                          ("spans", lambda c: {**c["spans"], "obs": [c["spans"]["obs"][0], c["spans"]["obs"][1] - 1]}),
                          ("position_ids", lambda c: [int(i) + 3 for i in range(len(c["ids"]))])):
        c = eng.ctx["h0_TT"]
        old = c.get(field, "absent")
        c[field] = change(c)
        try:
            ev = eng.op_edit_eval("z", "held", neutral=False, capability=False, generate=False, n_boot=10)
            assert "dataset:held" not in ev["base_reused"], field
            assert _all_deltas_zero(ev), field  # base is recomputed on the changed contexts, so a zero edit stays exactly zero
        finally:
            if old == "absent":
                c.pop(field)
            else:
                c[field] = old
    ev = eng.op_edit_eval("z", "held", neutral=False, capability=False, generate=False, n_boot=10)
    assert ev["base_reused"] == [] or "dataset:held" in ev["base_reused"]


def test_ci_false_is_not_declared_and_kl_micro_nats(eng):
    _zero_edit(eng, "z")
    ev = eng.op_edit_eval("z", "held", thresholds={"target_ci_excludes_zero": False, "max_kl": 1.0}, capability=False,
                          generate=False, n_boot=10)
    assert ev["verdict"]["decision"] == "keep" and all(c["check"].startswith("mean KL") for c in ev["verdict"]["checks"])
    assert ev["specificity"]["neutral"]["mean_kl_x1e6"] == 0.0
