"""head_sources: per-source decomposition of a head's output; exactness identities on the random tiny Qwen3
(CPU, fp32)."""

import numpy as np
import pytest
import torch

from interpctl._util import MOCK_MODEL
from ._ctx import two_by_two

TOL = 1e-4


@pytest.fixture(scope="module")
def eng(tmp_path_factory):
    pytest.importorskip("transformers")
    from interpctl.engine import Engine

    try:
        e = Engine(MOCK_MODEL, device="cpu", workdir=str(tmp_path_factory.mktemp("lab_src")))
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")
    two_by_two(e, "a", bake=False)  # readout suffix not in the context
    two_by_two(e, "b")  # question baked in
    return e


def _op(eng, **kw):
    """Unrounded result (Engine.call rounds floats to 4 decimals, too coarse for 1e-4 identities)."""
    with torch.inference_mode():
        return eng.op_head_sources(**kw)


def _all(eng, ctx, layer, head, **kw):
    return _op(eng, ctx=ctx, layer=layer, head=head, top=10**6, **kw)


def _actual_o(eng, ids, layer, head, positions):
    _, got = eng._forward([ids], [[]], capture={"head": [layer], "resid": [eng.L - 1]}, lp_pos=[[]])
    Wo = eng.layers[layer].self_attn.o_proj.weight.float()[:, head * eng.hd:(head + 1) * eng.hd]
    return got["head"][layer][0, positions, head] @ Wo.T, got


@pytest.mark.parametrize("layer,head", [(0, 0), (1, 1), (2, 3), (3, 2)])  # heads 0,1 / 2,3 share KV heads (GQA)
def test_contributions_sum_to_actual_oproj_and_weights_sum_to_one(eng, layer, head):
    r = _all(eng, "b_TT", layer, head)
    t = r["totals"]
    assert abs(t["weight_sum"] - 1) < TOL
    assert abs(sum(x["weight"] for x in r["tokens"]) - 1) < TOL  # per-token weights are complete
    assert t["z_rel_err"] < TOL and t["contrib_rel_err"] < TOL
    ids = eng.ctx["b_TT"]["ids"]
    o, _ = _actual_o(eng, ids, layer, head, [len(ids) - 1])
    assert abs(t["norm"] - float(o[0].norm())) < TOL * max(1, float(o[0].norm()))


@pytest.mark.parametrize("ctx", ["a_TT", "b_FT"])
def test_source_dla_sums_to_head_dla_from_op_dla(eng, ctx):
    d = eng.call("dla", {"ctx": ctx})
    arr = np.load(d["array"])  # [L, H] head DLA, computed independently from the captured o_proj input
    for layer, head in [(1, 0), (2, 3), (3, 1)]:
        r = _all(eng, ctx, layer, head)
        tot = sum(x["dla"] for x in r["tokens"])
        assert abs(tot - arr[layer, head]) < 1e-5 + TOL * abs(arr[layer, head])
        assert abs(r["totals"]["dla"] - arr[layer, head]) < 1e-5 and abs(r["totals"]["dla_actual"] - arr[layer, head]) < 1e-5
        assert abs(sum(x["dla"] for x in r["spans"]) - tot) < 1e-5
    assert r["readout"].startswith("logit(")


def test_unbaked_suffix_sources_appear(eng):
    r = _all(eng, "a_TT", 2, 1)
    assert any(x["span"] == "suffix" for x in r["tokens"])
    assert len(r["tokens"]) == len(eng.ctx["a_TT"]["ids"]) + len(eng._enc(eng.ctx["a_TT"]["metric"]["suffix"]))
    assert r["query"][0][0] == len(r["tokens"]) - 1  # decision = readout position (last suffix token)


def test_dir_projection(eng):
    eng.call("dir_diffmeans", {"name": "src_d", "pos_ctxs": ["b_TT"], "neg_ctxs": ["b_FT"], "layer": 2})
    layer, head = 1, 2
    r = _all(eng, "b_TT", layer, head, dir="src_d")
    ids = eng.ctx["b_TT"]["ids"]
    o, _ = _actual_o(eng, ids, layer, head, [len(ids) - 1])
    u = eng.dirs["src_d"]["vec"].float()
    u = u / u.norm()
    want = float(o[0] @ u)
    assert abs(sum(x["dla"] for x in r["tokens"]) - want) < 1e-5 + TOL * abs(want)
    assert r["readout"] == "dir:src_d"


def test_probe_metric_and_layer_cutoff(eng):
    eng.call("dir_diffmeans", {"name": "src_p", "pos_ctxs": ["b_TT"], "neg_ctxs": ["b_FT"], "layer": 2})
    m = {"probe": "src_p", "layer": 2}
    a = _all(eng, "b_TT", 2, 0, metric=m)
    b = _all(eng, "b_TT", 2, 0, dir="src_p")
    assert abs(a["totals"]["dla"] - b["totals"]["dla"]) < 1e-6
    r = _all(eng, "b_TT", 3, 0, metric=m)
    assert r["totals"]["dla"] == 0 and r["notes"]


def test_by_span_partition_and_fractions(eng):
    r = _op(eng, ctx="b_TT", layer=2, head=1, by="span")
    assert "tokens" not in r
    names = [x["span"] for x in r["spans"]]
    assert len(names) == len(set(names))
    assert abs(sum(x["weight"] for x in r["spans"]) - 1) < TOL
    assert sum(x["n_tokens"] for x in r["spans"]) == len(eng.ctx["b_TT"]["ids"])
    if abs(r["totals"]["dla"]) > 1e-6:
        assert abs(sum(x["dla_frac"] for x in r["spans"]) - 1) < 1e-3
    # span dla equals the sum of its tokens' dla
    t = _all(eng, "b_TT", 2, 1)
    for s in r["spans"]:
        assert abs(sum(x["dla"] for x in t["tokens"] if x["span"] == s["span"]) - s["dla"]) < 1e-5


def test_multi_query_average_matches_mean_of_single_queries(eng):
    span = eng.ctx["b_TT"]["spans"]["question"]
    qs = list(range(span[0], span[1]))
    r = _all(eng, "b_TT", 2, 1, query=qs, dir=None)
    assert r["totals"]["z_rel_err"] < TOL and abs(r["totals"]["dla"] - r["totals"]["dla_actual"]) < 1e-5
    singles = [_all(eng, "b_TT", 2, 1, query=[q]) for q in qs]
    assert abs(r["totals"]["dla"] - np.mean([s["totals"]["dla"] for s in singles])) < 1e-5
    w = {x["pos"]: x["weight"] for x in r["tokens"]}
    for p in (0, qs[0] - 1):
        assert abs(w[p] - np.mean([next(x["weight"] for x in s["tokens"] if x["pos"] == p) for s in singles])) < TOL
    assert abs(_all(eng, "b_TT", 2, 1, query="question")["totals"]["dla"] - r["totals"]["dla"]) < 1e-9


def test_attention_weights_match_eager_model_weights(eng):
    layer, head = 2, 3
    ids = eng.ctx["b_TT"]["ids"]
    eng.hf.set_attn_implementation("eager")
    try:
        _, got = eng._forward([ids], [[]], capture={"attnw": [layer]}, lp_pos=[[]])
    finally:
        eng.hf.set_attn_implementation("sdpa")
    w = got["attnw"][layer][0, head, -1].float().numpy()  # stored as fp16
    r = _all(eng, "b_TT", layer, head)
    mine = np.zeros(len(ids))
    for x in r["tokens"]:
        mine[x["pos"]] = x["weight"]
    assert np.abs(mine - w).max() < 2e-3


def test_errors_and_top(eng):
    from interpctl.engine import LabError

    for bad in ({"layer": 9, "head": 0}, {"layer": 0, "head": 9}, {"layer": 0, "head": 0, "by": "x"}):
        with pytest.raises(LabError):
            eng.call("head_sources", {"ctx": "b_TT", **bad})
    r = eng.call("head_sources", {"ctx": "b_TT", "layer": 1, "head": 0, "top": 3})
    assert len(r["tokens"]) == 3 and len(r["top_attended"]) == 5
    assert abs(r["tokens"][0]["dla"]) >= abs(r["tokens"][1]["dla"]) >= abs(r["tokens"][2]["dla"])
    assert "head_sources" in eng.ops_help()
