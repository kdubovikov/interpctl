"""qk_attrib on the random tiny Qwen3 (CPU, fp32): the query-side and key-side decompositions sum to the actual score,
the recomputed softmax is the model's eager attention, contrasts are differences of span means, planted weight
edits give known answers. Ops are called through op_* under inference_mode (Engine.call rounds to 4 decimals)."""

import json
import math

import pytest
import torch
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

from interpctl._util import MOCK_MODEL
from ._ctx import two_by_two

TOL = 2e-5
BIG = 10_000


@pytest.fixture(scope="module")
def eng(tmp_path_factory):
    pytest.importorskip("transformers")
    from interpctl.engine import Engine

    try:
        e = Engine(MOCK_MODEL, device="cpu", workdir=str(tmp_path_factory.mktemp("lab_qk")))
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")
    two_by_two(e, "b")
    two_by_two(e, "r", order="self_then_obs")
    return e


def qk(eng, **kw):
    kw.setdefault("top", BIG)
    kw.setdefault("detail", True)
    with torch.inference_mode():
        return eng.op_qk_attrib(**kw)


def vals(rows):
    return {r["comp"]: r["value"] for r in rows}


def eager_attention(eng, ctx, layer, head):
    """The model's own attention weights of one head (fp32, eager) -- independent of the op."""
    cap = {}
    att = eng.layers[layer].self_attn
    h = att.register_forward_hook(lambda m, a, o: cap.__setitem__("w", o[1][0, head].float()))
    eng.hf.set_attn_implementation("eager")
    try:
        with torch.inference_mode():
            eng._forward([eng.ctx[ctx]["ids"]], [[]], lp_pos=[[]])
    finally:
        h.remove()
        eng.hf.set_attn_implementation("sdpa")
    return cap["w"]


HEADS = [(0, 0), (1, 2), (2, 3), (3, 0), (3, 1), (3, 2), (3, 3)]  # all four query heads of layer 3 (2 per KV head)


@pytest.mark.parametrize("layer,head", HEADS)
def test_query_and_key_side_sum_to_actual_score(eng, layer, head):
    r = qk(eng, ctx="b_TT", layer=layer, head=head, query="question", keys=["obs", "self", "question"])
    assert r["recon"]["max_abs_err_scores"] < TOL
    for g in r["groups"].values():
        # sums of the rows themselves (top is huge, so every component is listed), not the op's own bookkeeping
        assert abs(sum(vals(g["query_side"]).values()) - g["score"]) < TOL
        assert abs(sum(vals(g["key_side"]).values()) - g["score"]) < TOL
        assert abs(sum(g["by_kind"]["query_side"].values()) - g["score"]) < TOL


def test_recomputed_softmax_is_eager_attention(eng):
    for ctx, layer, head in [("b_TT", 3, 1), ("r_FT", 2, 3), ("b_FF", 1, 0)]:
        r = qk(eng, ctx=ctx, layer=layer, head=head, query="question", verify=True)
        assert r["recon"]["attn_max_abs_err"] < 1e-6
        assert eng.hf.config._attn_implementation == "sdpa"  # switched back
    # independent check through logs: log A[q,a] - log A[q,b] == s(q,a) - s(q,b) for single keys
    c = eng.ctx["b_TT"]
    w = eager_attention(eng, "b_TT", 3, 1)
    qp = c["spans"]["question"][1] - 1
    pa, pb = c["spans"]["obs"][0] + 3, c["spans"]["self"][0] + 2
    r = qk(eng, ctx="b_TT", layer=3, head=1, query=qp, contrast=[[pa], [pb]])
    assert abs(r["contrast"]["mean"]["delta"] - math.log(float(w[qp, pa] / w[qp, pb]))) < TOL
    assert abs(r["contrast"]["max"]["delta"] - r["contrast"]["mean"]["delta"]) < TOL  # single-token groups


def test_contrast_is_difference_of_span_means_componentwise(eng):
    r = qk(eng, ctx="r_TF", layer=3, head=2, query="question", contrast=["obs", "self"], pairs=True, keys=["obs", "self"])
    g, con = r["groups"], r["contrast"]["mean"]
    assert abs(con["delta"] - (g["obs"]["score"] - g["self"]["score"])) < TOL
    assert abs(con["mean_a"] - g["obs"]["score"]) < TOL and abs(con["mean_b"] - g["self"]["score"]) < TOL
    for side in ("query_side", "key_side"):
        d = vals(con[side])
        a, b = vals(g["obs"][side]), vals(g["self"][side])
        assert abs(sum(d.values()) - con["delta"]) < TOL
        assert max(abs(d[k] - (a[k] - b[k])) for k in d) < TOL
    # pair values: sum to the score, and row / column marginals are the two sides
    P = {(p["query_comp"], p["key_comp"]): p["value"] for p in con["pairs"]}
    assert abs(sum(P.values()) - con["delta"]) < TOL and len(P) == r["n_components"] ** 2
    qs = vals(con["query_side"])
    for cq in qs:
        assert abs(sum(v for (a, _), v in P.items() if a == cq) - qs[cq]) < TOL
    ks = vals(con["key_side"])
    for ck in ks:
        assert abs(sum(v for (_, b), v in P.items() if b == ck) - ks[ck]) < TOL
    # max-token version is exact too
    m = r["contrast"]["max"]
    assert abs(sum(vals(m["query_side"]).values()) - m["delta"]) < TOL and abs(sum(vals(m["key_side"]).values()) - m["delta"]) < TOL
    assert abs(m["delta"] - (m["max_a"] - m["max_b"])) < TOL


def test_contrast_multi_query_mean(eng):
    qs = eng._pos(eng.ctx["b_FT"], "question")
    r = qk(eng, ctx="b_FT", layer=2, head=1, query="question", contrast=["obs", "self"])
    d = [qk(eng, ctx="b_FT", layer=2, head=1, query=p, contrast=["obs", "self"])["contrast"]["mean"]["delta"] for p in qs]
    assert abs(r["contrast"]["mean"]["delta"] - sum(d) / len(d)) < TOL


def test_layer0_is_embedding_only(eng):
    r = qk(eng, ctx="b_TT", layer=0, head=1, query="question", contrast=["obs", "self"], pairs=True)
    con = r["contrast"]["mean"]
    assert r["n_components"] == 2
    v = vals(con["query_side"])
    assert abs(v["emb"] - con["delta"]) < TOL and abs(v["other"]) < TOL
    assert abs(con["pairs"][0]["value"] - con["delta"]) < TOL and (con["pairs"][0]["query_comp"], con["pairs"][0]["key_comp"]) == ("emb", "emb")


def test_planted_zeroed_heads_contribute_nothing(eng):
    # zero layer 0's attention output: its heads vanish from both sides, the rest still sums exactly
    eng.call("weights_edit", {"param": "model.layers.0.self_attn.o_proj.weight", "op": "scale", "index": list(range(eng.d)), "factor": 0.0})
    try:
        r = qk(eng, ctx="b_TT", layer=2, head=0, query="question", contrast=["obs", "self"])
    finally:
        eng.call("weights_reset", {})
    con = r["contrast"]["mean"]
    for side in ("query_side", "key_side"):
        v = vals(con[side])
        assert all(abs(x) < TOL for k, x in v.items() if k.startswith("L0H"))
        assert abs(sum(v.values()) - con["delta"]) < TOL
    assert r["recon"]["max_abs_err_scores"] < TOL


def test_position_counterfactual_matches_hand_rope(eng):
    c = eng.ctx["b_TT"]
    L, h, kvh = 3, 1, 0
    qp = c["spans"]["question"][1] - 1
    pa, pb = c["spans"]["obs"][0] + 4, c["spans"]["self"][0] + 1
    r = qk(eng, ctx="b_TT", layer=L, head=h, query=qp, contrast=[[pa], [pb]])
    pos = r["contrast"]["position"]["mean_score"]
    # hand computation from the model's own q_norm / k_norm outputs and the library RoPE
    cap = {}
    att = eng.layers[L].self_attn
    hs = [att.q_norm.register_forward_hook(lambda m, a, o: cap.__setitem__("q", o[0, :, h].float())),
          att.k_norm.register_forward_hook(lambda m, a, o: cap.__setitem__("k", o[0, :, kvh].float())),
          att.register_forward_pre_hook(lambda m, a, kw: cap.__setitem__("pe", kw["position_embeddings"]), with_kwargs=True)]
    with torch.inference_mode():
        eng._forward([c["ids"]], [[]], lp_pos=[[]])
    for x in hs:
        x.remove()
    cos, sin = cap["pe"]

    def score(kpos_content, kpos_rope):
        q, _ = apply_rotary_pos_emb(cap["q"][qp][None, None, None], cap["q"][qp][None, None, None], cos[:, qp:qp + 1], sin[:, qp:qp + 1])
        _, k = apply_rotary_pos_emb(cap["k"][kpos_content][None, None, None], cap["k"][kpos_content][None, None, None],
                                    cos[:, kpos_rope:kpos_rope + 1], sin[:, kpos_rope:kpos_rope + 1])
        return float((q.flatten() @ k.flatten()) * att.scaling)
    s = pos["scores"]
    assert abs(s["a@a"] - score(pa, pa)) < TOL and abs(s["b@b"] - score(pb, pb)) < TOL
    assert abs(s["a@b"] - score(pa, pb)) < TOL and abs(s["b@a"] - score(pb, pa)) < TOL
    assert abs(pos["positional"] + pos["content"] - pos["delta"]) < TOL
    assert abs(pos["delta"] - (s["a@a"] - s["b@b"])) < TOL
    assert r["contrast"]["position"]["n_noncausal"] == 0
    # log-mass version with two-token spans (equal length: k-th <-> k-th): lse over the span's scores, by hand
    pa2, pb2 = [pa, pa + 1], [pb, pb + 1]
    r2 = qk(eng, ctx="b_TT", layer=L, head=h, query=qp, contrast=[pa2, pb2])["contrast"]["position"]["log_mass"]
    lse = lambda xs: float(torch.logsumexp(torch.tensor(xs), 0))
    aa = lse([score(k, k) for k in pa2]); bb = lse([score(k, k) for k in pb2])
    ab = lse([score(k, m) for k, m in zip(pa2, pb2)]); ba = lse([score(m, k) for k, m in zip(pa2, pb2)])
    assert abs(r2["lse"]["a@a"] - aa) < TOL and abs(r2["lse"]["b@b"] - bb) < TOL
    assert abs(r2["lse"]["a@b"] - ab) < TOL and abs(r2["lse"]["b@a"] - ba) < TOL
    assert abs(r2["delta"] - (aa - bb)) < TOL
    assert abs(r2["positional"] - 0.5 * ((aa - ab) + (ba - bb))) < TOL and abs(r2["positional"] + r2["content"] - r2["delta"]) < TOL


def test_position_counterfactual_antisymmetry_and_mass(eng):
    r1 = qk(eng, ctx="r_FT", layer=3, head=3, query="question", contrast=["obs", "self"])["contrast"]
    r2 = qk(eng, ctx="r_FT", layer=3, head=3, query="question", contrast=["self", "obs"])["contrast"]
    for t in ("mean_score", "log_mass"):
        for k in ("delta", "positional", "content"):
            assert abs(r1["position"][t][k] + r2["position"][t][k]) < TOL
    assert abs(r1["softmax"]["log_mass_ratio"] + r2["softmax"]["log_mass_ratio"]) < TOL
    assert abs(r1["mean"]["delta"] + r2["mean"]["delta"]) < TOL
    m = r1["position"]["attn_mass"]
    assert 0 <= m["a"] <= 1 and 0 <= m["a_after_swap"] <= 1 and 0 <= m["b_after_swap"] <= 1


def test_errors_and_hygiene(eng):
    from interpctl.engine import LabError

    with pytest.raises(LabError):
        qk(eng, ctx="b_TT", layer=99, head=0)
    with pytest.raises(LabError):
        qk(eng, ctx="b_TT", layer=2, head=0, contrast=["obs", "obs"])
    with pytest.raises(LabError):
        qk(eng, ctx="b_TT", layer=2, head=0, query="all")
    with pytest.raises(LabError):
        qk(eng, ctx="b_TT", layer=2, head=0, keys=["nope"])
    r = qk(eng, ctx="b_TT", layer=2, head=0, top=3)  # default keys = all spans, default query = decision
    assert set(r["groups"]) == set(eng.ctx["b_TT"]["spans"]) and len(r["groups"]["obs"]["query_side"]) == 3
    r = eng.call("qk_attrib", {"ctx": "b_TT", "layer": 3, "head": 0, "contrast": ["obs", "self"], "pairs": True, "top": 2, "detail": True})
    assert len(r["contrast"]["mean"]["pairs"]) == 2 and "qk_attrib" in eng.ops_help()


# ---------------------------------------------------------------- softmax-faithful contrast (log mass ratio)
def eager_masses(eng, ctx, layer, head, qs, PA, PB):
    w = eager_attention(eng, ctx, layer, head)
    a, b = w[qs][:, PA].sum(-1), w[qs][:, PB].sum(-1)
    return a, b


@pytest.mark.parametrize("ctx,layer,head", [("b_TT", 3, 1), ("r_FT", 2, 3), ("b_FF", 3, 2)])
def test_softmax_target_is_log_mass_ratio_and_exact(eng, ctx, layer, head):
    c = eng.ctx[ctx]
    qs = eng._pos(c, "question")
    PA, PB = eng._pos(c, "obs"), eng._pos(c, "self")
    r = qk(eng, ctx=ctx, layer=layer, head=head, query="question", contrast=["obs", "self"], pairs=True)["contrast"]
    sm = r["softmax"]
    a, b = eager_masses(eng, ctx, layer, head, qs, PA, PB)  # the model's own attention, independent of the op
    assert abs(sm["log_mass_ratio"] - float(torch.log(a / b).mean())) < TOL
    assert abs(sm["mass_a"] - float(a.mean())) < TOL and abs(sm["mass_b"] - float(b.mean())) < TOL
    assert abs(sm["log_mean_mass_ratio"] - math.log(float(a.mean() / b.mean()))) < TOL
    assert abs(sm["frac_queries_a"] - float((a > b).float().mean())) < TOL
    assert all(abs(x["log_mass_ratio"] - float(torch.log(a[i] / b[i]))) < TOL for i, x in enumerate(sm["per_query"]))
    # log(mass_A/mass_B) = attention-weighted mean score difference + entropy term
    assert abs(sm["log_mass_ratio"] - (sm["weighted_delta"] + sm["entropy_term"])) < TOL
    assert abs(sm["delta"] - sm["weighted_delta"]) < TOL
    # both sides, and the pairs, sum exactly to the attributed (weighted) delta
    for side in ("query_side", "key_side"):
        assert abs(sum(vals(sm[side]).values()) - sm["weighted_delta"]) < TOL
    assert abs(sum(p["value"] for p in sm["pairs"]) - sm["weighted_delta"]) < TOL
    # entropy of a within-span softmax is at most log n
    assert sm["entropy_a"] <= math.log(len(PA)) + TOL and sm["entropy_b"] <= math.log(len(PB)) + TOL
    # position split of the log mass ratio adds up and starts from the same number
    lm = r["position"]["log_mass"]
    assert abs(lm["delta"] - sm["log_mass_ratio"]) < TOL and abs(lm["positional"] + lm["content"] - lm["delta"]) < TOL
    assert r["verdict"]["prefers"]["softmax"] == ("obs" if sm["log_mass_ratio"] > 0 else "self")


def test_planted_mean_and_mass_disagree_in_sign(eng):
    """Spans of different length: A = one key, B = two keys of nearly equal score. The unweighted mean says A wins while the
    attention mass says B wins (log(w_p / (w1 + w2)) < 0 < log w_p - (log w1 + log w2)/2). 'softmax' must follow the mass."""
    ctx, layer, head = "b_TT", 3, 1
    c = eng.ctx[ctx]
    qp = c["spans"]["question"][1] - 1
    w = eager_attention(eng, ctx, layer, head)[qp, :qp]
    lw = torch.log(w)
    best = None
    cand = [int(i) for i in w.topk(40).indices]  # the keys with real mass (random tiny model: ~uniform otherwise)
    for p in cand:
        for q1 in cand:
            for q2 in cand:
                if len({p, q1, q2}) < 3 or q1 > q2:
                    continue
                mean_d = float(lw[p] - 0.5 * (lw[q1] + lw[q2]))
                lmr = float(lw[p] - torch.log(w[q1] + w[q2]))
                if mean_d > 0.05 and lmr < -0.05 and (best is None or min(mean_d, -lmr) > best[0]):
                    best = (min(mean_d, -lmr), p, q1, q2, mean_d, lmr)
    assert best is not None
    _, p, q1, q2, mean_d, lmr = best
    r = qk(eng, ctx=ctx, layer=layer, head=head, query=qp, contrast=[[p], [q1, q2]])["contrast"]
    assert r["mean"]["delta"] > 0 > r["softmax"]["log_mass_ratio"]
    assert abs(r["mean"]["delta"] - mean_d) < TOL and abs(r["softmax"]["log_mass_ratio"] - lmr) < TOL
    assert r["verdict"]["prefers"]["softmax"] == "pos%s" % [q1, q2] and r["verdict"]["agree"] is False
    # for one query the weighted target is exact as well: weighted score difference + entropy_term (= -log 2-ish for B)
    sm = r["softmax"]
    assert abs(sm["weighted_delta"] + sm["entropy_term"] - lmr) < TOL
    assert abs(sum(vals(sm["query_side"]).values()) - sm["weighted_delta"]) < TOL
    assert abs(sum(vals(sm["key_side"]).values()) - sm["weighted_delta"]) < TOL
    assert sm["entropy_a"] == pytest.approx(0.0, abs=TOL) and 0 < sm["entropy_b"] <= math.log(2) + TOL


def test_contrast_span_after_queries_and_partial_spans(eng):
    from interpctl.engine import LabError

    c = eng.ctx["b_TT"]
    s0, s1 = c["spans"]["self"]
    # a span lying entirely after the last query: clean LabError, not an IndexError
    with pytest.raises(LabError):
        qk(eng, ctx="b_TT", layer=2, head=0, query=c["spans"]["obs"][0] + 2, contrast=["obs", "self"])
    # query in the middle of span B: the later part of B is not causal for it and is simply excluded
    qp = s0 + 3
    r = qk(eng, ctx="b_TT", layer=2, head=1, query=qp, contrast=["obs", "self"], keys=["obs", "self"])
    w = eager_attention(eng, "b_TT", 2, 1)
    a, b = float(w[qp, eng._pos(c, "obs")].sum()), float(w[qp, s0:qp + 1].sum())
    assert abs(r["contrast"]["softmax"]["log_mass_ratio"] - math.log(a / b)) < TOL
    assert abs(sum(vals(r["contrast"]["softmax"]["key_side"]).values()) - r["contrast"]["softmax"]["weighted_delta"]) < TOL
    assert r["contrast"]["position"]["n_noncausal"] >= 0 and r["contrast"]["position"]["log_mass"]["delta"] == pytest.approx(math.log(a / b), abs=TOL)
    # a key group entirely after the query: no valid queries -> None, not 0
    g = qk(eng, ctx="b_TT", layer=2, head=1, query=c["spans"]["obs"][0] + 2, keys=["self"])["groups"]["self"]
    assert g["n_valid_queries"] == 0 and g["score"] is None and g["mass"] is None


# ---------------------------------------------------------------- compact default return
@pytest.mark.parametrize("ctx,layer,head", [("b_TT", 3, 1), ("r_FT", 2, 3)])
def test_compact_agrees_with_detail_on_every_shared_number(eng, ctx, layer, head):
    kw = dict(ctx=ctx, layer=layer, head=head, query="question", contrast=["obs", "self"])
    full = qk(eng, **kw, top=5)  # detail=True
    cmp_ = qk(eng, **kw, top=5, detail=False)
    assert "query_side" not in cmp_["contrast"] and cmp_["array"] and "per_query" not in str(cmp_)
    c, sm, f = cmp_["contrast"], full["contrast"]["softmax"], full["contrast"]
    for k in ("log_mass_ratio", "weighted_delta", "entropy_term", "mass_a", "mass_b", "frac_queries_a"):
        assert c[k] == sm[k]
    assert c["mean_delta"] == f["mean"]["delta"] and c["max_delta"] == f["max"]["delta"]
    assert c["prefers"] == f["verdict"]["prefers"] and c["agree"] == f["verdict"]["agree"]
    for t in ("log_mass", "mean_score"):
        for k in ("delta", "positional", "content"):
            assert c["position"][t][k] == f["position"][t][k]
    assert c["position"]["attn_mass"] == f["position"]["attn_mass"]
    att = c["attrib_of_weighted_delta"]
    assert att["residual"] == sm["residual"] and att["by_kind"] == sm["by_kind"]
    for side in ("query_side", "key_side"):
        assert att[side] == [[r["comp"], r["value"]] for r in sm[side]] and len(att[side]) == 5
    for lab, g in cmp_["groups"].items():
        assert g["score"] == full["groups"][lab]["score"] and g["mass"] == full["groups"][lab]["mass"]
        assert g["n_tokens"] == full["groups"][lab]["n_tokens"]
    assert cmp_["recon"] == full["recon"] and cmp_["query"] == full["query"][:3]
    # the saved arrays are identical (computed numbers did not change)
    import numpy as np
    assert np.array_equal(np.load(cmp_["array"]), np.load(full["array"]))
    # top rows are the largest |value| and signed
    allq = qk(eng, **kw)["contrast"]["softmax"]["query_side"]  # all components
    best = sorted(allq, key=lambda r: -abs(r["value"]))[:5]
    assert [r["comp"] for r in best] == [r[0] for r in att["query_side"]]


def test_compact_default_is_small_and_has_headline_fields(eng):
    kw = {"ctx": "b_TT", "layer": 3, "head": 1, "contrast": ["obs", "self"]}
    r = eng.call("qk_attrib", kw)  # through Engine.call: default is compact, rounded to 4 decimals
    n = len(json.dumps(r)) - len(r["array"])  # the saved-array path depends on the workdir
    assert n < 1400, n
    assert set(r) >= {"groups", "contrast", "recon", "array", "query"} and "key_side" in r["contrast"]["attrib_of_weighted_delta"]
    full = eng.call("qk_attrib", {**kw, "detail": True})
    assert len(json.dumps(full)) > 4 * n
    # also with verify, pairs and explicit keys the compact stays short
    r = eng.call("qk_attrib", {**kw, "verify": True, "pairs": True, "keys": ["obs", "self"]})
    assert len(json.dumps(r)) < 2000


def test_compact_without_contrast_lists_groups(eng):
    r = qk(eng, ctx="b_TT", layer=2, head=0, detail=False)
    full = qk(eng, ctx="b_TT", layer=2, head=0, top=3)
    assert set(r["groups"]) == set(full["groups"]) and "contrast" not in r
    for lab, g in r["groups"].items():
        assert g["score"] == full["groups"][lab]["score"] and len(g["query_side"]) == 3
        assert g["query_side"] == [[x["comp"], x["value"]] for x in full["groups"][lab]["query_side"]][:3]
    assert len(json.dumps(eng.call("qk_attrib", {"ctx": "b_TT", "layer": 2, "head": 0}))) < 2500
