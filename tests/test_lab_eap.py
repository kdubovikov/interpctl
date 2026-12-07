"""Edge attribution (atp site=edge, method=grad|ig) and integrated-gradient node attribution on the random tiny Qwen3
(CPU, fp32). The metric gaps of the mock are tiny and the model is close to linear, so first-order estimates track the
exact path_patch numbers closely; the thresholds below are set well under what was measured (Spearman 0.995-0.999)."""
import json

import numpy as np
import pytest

from interpctl._util import MOCK_MODEL
from ._ctx import two_by_two

PAIRS = [("b_TT", "b_FT"), ("b_FF", "b_TT")]
SENDERS = [[l, h] for l in range(3) for h in range(4)] + [["mlp", l] for l in range(3)]


@pytest.fixture(scope="module")
def eng(tmp_path_factory):
    pytest.importorskip("transformers")
    from interpctl.engine import Engine

    try:
        e = Engine(MOCK_MODEL, device="cpu", workdir=str(tmp_path_factory.mktemp("eap")))
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")
    two_by_two(e, "a", bake=False)
    two_by_two(e, "b")  # baked context: the 'logits' receiver needs it
    return e


def _edges(eng, src, dst, method, **kw):
    a = {"src": src, "dst": dst, "site": "edge", "method": method, "top": 5000, "senders": SENDERS, **kw}
    return eng.call("atp", a)


def _exact(eng, src, dst, keys, metric=None):
    return np.array([eng.call("path_patch", {"src": src, "dst": dst, "senders": [json.loads(s)],
                                             "receivers": [json.loads(r)], "metric": metric})["recovery"] for s, r in keys])


def _spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def _table(res):
    return {(json.dumps(e["sender"]), json.dumps(e["receiver"])): e["score"] for e in res["edges"]}


def test_output_contract(eng):
    r = eng.call("atp", {"src": "b_TT", "dst": "b_FT", "site": "edge", "top": 7})
    assert r["estimate"] is True and r["verify"] == "path_sweep" and r["method"] == "grad"
    assert len(r["edges"]) == 7 and set(r["edges"][0]) == {"sender", "receiver", "score"}
    assert abs(r["edges"][0]["score"]) >= abs(r["edges"][-1]["score"])  # ranked by |score|
    assert ["embed"] in r["senders"] and "logits" in r["receivers"] and r["n_passes"] == 1
    assert {"max_abs", "p99_abs", "top_above_control_max", "kind"} <= set(r["control"])
    assert np.isfinite(np.load(r["array"])).all()


def test_grad_edges_match_path_patch(eng):
    for src, dst in PAIRS:
        g = _edges(eng, src, dst, "grad")
        t = _table(g)
        top = sorted(t, key=lambda k: -abs(t[k]))[:30]
        ex = _exact(eng, src, dst, top)
        assert _spearman(np.array([t[k] for k in top]), ex) > 0.95
        # top-k overlap: the 10 strongest edges by exact effect among the 30 are mostly in the estimate's top 15
        exact_top = {top[i] for i in np.argsort(-np.abs(ex))[:10]}
        assert len(exact_top & set(top[:15])) >= 7


def test_ig_at_least_as_close_as_grad(eng):
    err = {"grad": 0.0, "ig": 0.0}
    for src, dst in PAIRS:
        res = {m: _edges(eng, src, dst, m, senders=None, layers=[0, 3]) for m in err}
        assert res["ig"]["n_passes"] == 8 * 15 and res["ig"]["method"] == "ig"
        t = {m: _table(r) for m, r in res.items()}
        top = sorted(t["ig"], key=lambda k: -abs(t["ig"][k]))[:25]
        ex = _exact(eng, src, dst, top)
        for m in err:
            err[m] += float(np.abs(np.array([t[m][k] for k in top]) - ex).mean())
        assert _spearman(np.array([t["ig"][k] for k in top]), ex) > 0.95
    assert err["ig"] <= err["grad"], err


def test_top_edges_feed_path_sweep(eng):
    r = eng.call("atp", {"src": "b_TT", "dst": "b_FT", "site": "edge", "senders": SENDERS, "top": 3})
    e = [x for x in r["edges"] if x["sender"] != ["embed"]][0]
    ps = eng.call("path_sweep", {"src": "b_TT", "dst": "b_FT", "receivers": [e["receiver"]], "senders": [e["sender"]]})
    assert abs(ps["top"][0][-1] - e["score"]) < 0.1 * abs(e["score"]) + 0.01


def test_ig_edges_sum_to_total_patch(eng):
    # with every receiver position included, IG's completeness: the edges out of one sender add up to its plain patch
    for sender in ([1, 1], ["mlp", 1]):
        kw = dict(senders=[sender], receiver_pos="all", kv_pos="all")
        ig, gr = _edges(eng, "b_TT", "b_FT", "ig", **kw), _edges(eng, "b_TT", "b_FT", "grad", **kw)
        if sender[0] == "mlp":
            exact = eng.call("patch_sweep", {"src": "b_TT", "dst": "b_FT", "layers": [1], "pos": ["all"], "site": "mlp"})["recovery"][0][0]
        else:
            exact = eng.call("head_sweep", {"src": "b_TT", "dst": "b_FT", "heads": [sender], "pos": "all",
                                           "together": True})["recovery"]
        assert abs(ig["sum_score"] - exact) <= abs(gr["sum_score"] - exact) + 1e-3
        assert abs(ig["sum_score"] - exact) < 0.1 * abs(exact) + 0.02


def test_node_ig_matches_head_sweep(eng):
    hs = eng.call("head_sweep", {"src": "b_TT", "dst": "b_FT"})
    ig = eng.call("atp", {"src": "b_TT", "dst": "b_FT", "site": "head", "method": "ig", "top": 8})
    gr = eng.call("atp", {"src": "b_TT", "dst": "b_FT", "site": "head", "top": 8})
    assert ig["method"] == "ig" and ig["estimate"] is True and ig["ig_steps"] == 8
    arr = np.load(ig["array"])
    assert arr.shape == (4, 4)
    ex = np.load(hs["array"]).reshape(4, 4)
    e_ig, e_gr = np.abs(arr - ex).mean(), np.abs(np.load(gr["array"]) - ex).mean()
    assert e_ig <= e_gr + 1e-3


def test_node_ig_other_sites(eng):
    # IG vs exact patch_sweep: at least as close as the first-order estimate, summed over sites (resid is the nonlinear one)
    err = {"grad": 0.0, "ig": 0.0}
    for site in ("resid", "attn", "mlp"):
        kw = {"src": "b_TT", "dst": "b_FT", "site": site, "pos": ["decision", "obs"]}
        ps = eng.call("patch_sweep", {"src": "b_TT", "dst": "b_FT", "site": site, "pos": ["decision", "obs"]})
        ex = np.array(ps["recovery"])
        for m, a in (("ig", {"method": "ig"}), ("grad", {})):
            est = np.array(eng.call("atp", {**kw, **a})["recovery_est"])
            assert est.shape == ex.shape == (4, 2) and np.isfinite(est).all()
            err[m] += float(np.abs(est - ex).mean())
    assert err["ig"] <= err["grad"], err


def test_resid_ig_final_layer_is_exact(eng):
    # the last layer's residual output is linear in the metric's read (final norm aside): IG ~ plain patch
    ig = eng.call("atp", {"src": "b_TT", "dst": "b_FT", "site": "resid", "method": "ig", "pos": ["all"]})
    ps = eng.call("patch_sweep", {"src": "b_TT", "dst": "b_FT", "layers": [3], "pos": ["all"]})
    assert abs(ig["recovery_est"][3][0] - ps["recovery"][0][0]) < 0.05 * abs(ps["recovery"][0][0]) + 0.02


def test_probe_metric_unbaked(eng):
    eng.call("dir_diffmeans", {"name": "pr_eap", "pos_ctxs": ["a_TT", "a_TF"], "neg_ctxs": ["a_FT", "a_FF"], "layer": 2})
    m = {"probe": "pr_eap", "layer": 2}
    r = eng.call("atp", {"src": "a_TT", "dst": "a_FT", "site": "edge", "method": "ig", "metric": m, "top": 300})
    # nothing above the probe layer can matter
    assert all(e["receiver"] == "logits" or e["receiver"][0 if e["receiver"][0] != "mlp" else 1] <= 2 for e in r["edges"])
    assert "logits" not in r["receivers"]
    real = [e for e in r["edges"] if e["sender"] != ["embed"]][:6]
    assert len(real) == 6
    ex = _exact(eng, "a_TT", "a_FT", [(json.dumps(e["sender"]), json.dumps(e["receiver"])) for e in real], m)
    got = [e["score"] for e in real]
    assert np.abs(np.array(got) - ex).max() < 0.1 * np.abs(ex).max() + 0.02


def test_user_errors(eng):
    from interpctl.engine import LabError

    base = {"src": "b_TT", "dst": "b_FT", "site": "edge"}
    with pytest.raises(LabError):
        eng.call("atp", {**base, "method": "nope"})
    with pytest.raises(LabError):
        eng.call("atp", {**base, "ig_steps": 0, "method": "ig"})
    with pytest.raises(LabError):
        eng.call("atp", {**base, "layers": [0, 2], "senders": [[0, 0]]})
    with pytest.raises(LabError):  # no valid pairs: sender after receiver
        eng.call("atp", {**base, "senders": [[3, 0]], "receivers": [[1, 0, "q"]]})
    with pytest.raises(LabError):
        eng.call("atp", {"src": "b_TT", "dst": "b_TT", "site": "edge"})
    eng.call("dir_diffmeans", {"name": "pr_eap2", "pos_ctxs": ["a_TT"], "neg_ctxs": ["a_FT"], "layer": 2})
    with pytest.raises(LabError):  # logits receiver with a probe metric
        eng.call("atp", {"src": "a_TT", "dst": "a_FT", "site": "edge", "receivers": ["logits"],
                         "metric": {"probe": "pr_eap2", "layer": 2}})
    with pytest.raises(LabError):
        eng.call("atp", {**base, "site": "bogus", "method": "ig"})


def test_existing_atp_unchanged(eng):
    r = eng.call("atp", {"src": "b_TT", "dst": "b_FT", "site": "head"})
    assert "check" in r and "estimate" not in r  # the first-order node path is the old code


def test_sandwich_norm_model_rejected(tmp_path):
    pytest.importorskip("transformers")
    from interpctl.engine import Engine, LabError
    from interpctl.engine import MOCK_GEMMA2

    try:
        e = Engine(MOCK_GEMMA2, device="cpu", workdir=str(tmp_path))
    except OSError:
        pytest.skip("tokenizer not cached")
    two_by_two(e, "b")
    with pytest.raises(LabError):
        e.call("atp", {"src": "b_TT", "dst": "b_FT", "site": "edge"})
