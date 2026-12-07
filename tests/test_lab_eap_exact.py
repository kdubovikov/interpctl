"""Exact checks for atp site=edge / method=ig on the random tiny Qwen3 (CPU, fp32).
Exact references: path_patch (single edge), the full src run (embedding completeness), the HEAD version of op_atp."""
import inspect
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from interpctl._util import MOCK_MODEL
from ._ctx import two_by_two

ROOT = Path(__file__).resolve().parents[1]
BASE = {"src": "b_TT", "dst": "b_FT"}


@pytest.fixture(scope="module")
def eng(tmp_path_factory):
    pytest.importorskip("transformers")
    from interpctl.engine import Engine

    try:
        e = Engine(MOCK_MODEL, device="cpu", workdir=str(tmp_path_factory.mktemp("eaprev")))
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")
    two_by_two(e, "a", bake=False)
    two_by_two(e, "b")
    return e


# receiver [2, 3, "k"]: head 3 is in KV group 1, whose first head is 2 -> named [2, 2, "k"]
EDGES = [([1, 1], [2, 0, "q"], [2, 0, "q"]), ([0, 2], [2, 3, "k"], [2, 2, "k"]), ([0, 2], [2, 3, "v"], [2, 2, "v"]),
         ([1, 3], ["mlp", 1], ["mlp", 1]), (["mlp", 0], ["mlp", 2], ["mlp", 2]), ([2, 1], "logits", "logits"),
         (["mlp", 3], "logits", "logits")]


@pytest.mark.parametrize("kw", [{}, {"sender_pos": "decision", "receiver_pos": "all"}])
def test_ig_single_edge_converges_to_path_patch(eng, kw):
    # with one sender and one receiver, IG integrates exactly the path_patch function: it must converge to it
    for s, r, rname in EDGES:
        ex = eng.call("path_patch", {**BASE, "senders": [s], "receivers": [r], **kw})["recovery"]
        a = eng.call("atp", {**BASE, "site": "edge", "method": "ig", "ig_steps": 16, "senders": [s], "receivers": [r],
                             **kw})
        e = a["edges"][0]
        assert e["sender"] == s and e["receiver"] == rname
        assert abs(e["score"] - ex) < 0.03 * abs(ex) + 1.5e-3, (s, r, kw, e["score"], ex)
        # the returned names round-trip through path_patch to the same number
        ex2 = eng.call("path_patch", {**BASE, "senders": [e["sender"]], "receivers": [e["receiver"]], **kw})["recovery"]
        assert ex2 == pytest.approx(ex, abs=1e-9)


def test_grad_score_independent_of_receiver_set(eng):
    # first-order scores are linear: an edge's grad score must not depend on which other receivers are scored
    full = eng.call("atp", {**BASE, "site": "edge", "top": 100000})
    t = {(json.dumps(e["sender"]), json.dumps(e["receiver"])): e["score"] for e in full["edges"]}
    for s, r, rname in EDGES:
        one = eng.call("atp", {**BASE, "site": "edge", "senders": [s], "receivers": [r]})["edges"][0]["score"]
        assert one == pytest.approx(t[(json.dumps(s), json.dumps(rname))], abs=2e-4)


def test_embed_sender_ig_completeness(eng):
    # patching every embedding at every position == running src; IG over all receivers/positions must sum to ~1
    a = eng.call("atp", {**BASE, "site": "edge", "method": "ig", "ig_steps": 8, "senders": ["embed"],
                         "receiver_pos": "all", "kv_pos": "all", "top": 100000})
    assert a["senders"] == [["embed"]]
    assert abs(a["sum_score"] - 1.0) < 0.05, a["sum_score"]


def _valid(s, r):
    sl = -1 if s == ["embed"] else (s[1] if s[0] == "mlp" else s[0])
    if r == "logits":
        return True
    if r[0] == "mlp":
        return sl <= r[1] if (s != ["embed"] and s[0] != "mlp") else sl < r[1]
    return sl < r[0]


def test_listed_edges_are_valid_pairs(eng):
    # every listed edge must be one path_sweep accepts; invalid (sender after receiver) pairs are not edges
    a = eng.call("atp", {**BASE, "site": "edge", "top": 100000})
    bad = [e for e in a["edges"] if not _valid(e["sender"], e["receiver"])]
    assert len(a["edges"]) <= a["n_edges"] and not bad, (len(a["edges"]), a["n_edges"], bad[:3])


def test_control_has_same_norm_as_real_delta(eng):
    # spec: control = random sender delta of the SAME norm and positions. Recompute it independently (mask, then rescale;
    # first-order through the exact grads at dst) and check the op reports the same control and that norms match.
    cd, cs = eng._get_ctx("b_FT"), eng._get_ctx("b_TT")
    senders = [[0, 1], [1, 2], ["mlp", 0], ["mlp", 2]]
    receivers = [[2, 0, "q"], [3, 1, "q"], ["mlp", 3], "logits"]
    # precision="full": m_src - m_dst is ~4e-3 on these contexts, so 4-decimal rounding of the two would move den by ~1%
    a = eng.call("atp", {**BASE, "site": "edge", "senders": senders, "receivers": receivers, "top": 100, "precision": "full"})
    m = eng._metric(cd, None)
    S, R = eng._eap_senders(senders, None), eng._eap_receivers(receivers, m)
    D, _ = eng._eap_deltas(cs, cd, S, "all")
    gen = torch.Generator().manual_seed(0)
    Dr = torch.randn(D.shape, generator=gen) * (D.abs().sum(-1, keepdim=True) > 0)
    Dr = Dr * (D.flatten(1).norm(dim=1) / Dr.flatten(1).norm(dim=1))[:, None, None]
    assert torch.allclose(Dr.flatten(1).norm(dim=1), D.flatten(1).norm(dim=1), rtol=1e-4)
    assert torch.equal((Dr != 0).any(-1), (D != 0).any(-1))
    rpos, kvpos = torch.tensor(eng._pos(cd, "decision")), torch.tensor(eng._pos(cd, "all"))
    pos_of = [kvpos if r[0] in ("k", "v") else rpos for r in R]
    gs = eng._eap_grads(cd, m, [eng._eap_pt(r, p, torch.zeros(1, len(p), D.shape[-1])) for r, p in zip(R, pos_of)])
    den = a["m_src"] - a["m_dst"]
    ctrl = np.array([[abs(float((g[0] * Dr[i, p]).sum()) / den) if eng._eap_valid(s, r, eng.L) else 0.0
                      for r, g, p in zip(R, gs, pos_of)] for i, s in enumerate(S)])
    assert a["control"]["max_abs"] == pytest.approx(ctrl.max(), rel=1e-3, abs=1e-4)


def test_explicit_sender_above_probe_layer_is_an_error(eng):
    from interpctl.engine import LabError

    eng.call("dir_diffmeans", {"name": "pr_rev3", "pos_ctxs": ["a_TT"], "neg_ctxs": ["a_FT"], "layer": 1})
    with pytest.raises(LabError, match="probe reads layer 1"):
        eng.call("atp", {"src": "a_TT", "dst": "a_FT", "site": "edge", "senders": [[3, 0], [0, 0]],
                         "metric": {"probe": "pr_rev3", "layer": 1}})


def test_all_valid_edges_listed_once(eng):
    a = eng.call("atp", {**BASE, "site": "edge", "top": 10 ** 6})
    keys = [(json.dumps(e["sender"]), json.dumps(e["receiver"])) for e in a["edges"]]
    assert len(keys) == len(set(keys)) == a["n_edges"]
    sc = [abs(e["score"]) for e in a["edges"]]
    assert sc == sorted(sc, reverse=True)
    # two heads of one KV group name the same k receiver: path_patch treats them as one, so must atp
    b = eng.call("atp", {**BASE, "site": "edge", "senders": [[0, 1]], "receivers": [[2, 2, "k"], [2, 3, "k"]]})
    assert len(b["edges"]) == 1 and b["edges"][0]["receiver"] == [2, 2, "k"]


def test_control_present_and_sane(eng):
    a = eng.call("atp", {**BASE, "site": "edge", "method": "ig", "senders": [[1, 1], ["mlp", 1]]})
    c = a["control"]
    assert c["max_abs"] >= c["p99_abs"] >= 0 and 0 <= c["top_above_control_max"] <= len(a["edges"])
    assert a["estimate"] is True and a["verify"] == "path_sweep" and a["n_passes"] == 2 * 8


@pytest.mark.parametrize("args", [{"site": "head"}, {"site": "resid", "pos": ["decision", "obs"]},
                                  {"site": "mlp"}, {"site": "attn", "pos": "all"}])
def test_default_atp_never_routes_to_eap(eng, args, monkeypatch):
    """Default atp (node sites, method=grad) must take the pre-v6 path: the EapOps dispatch is never entered, and an
    explicit method='grad' gives the identical result."""
    def boom(*a, **k):
        raise AssertionError("default atp routed to EapOps")
    plain = eng.call("atp", {**BASE, **args})
    with monkeypatch.context() as m:
        m.setattr(eng, "_eap_atp", boom)
        assert eng.call("atp", {**BASE, **args}).keys() == plain.keys()
    grad = eng.call("atp", {**BASE, **args, "method": "grad"})
    for k in plain:
        if k == "array":
            assert np.array_equal(np.load(plain[k]), np.load(grad[k]))
        else:
            assert plain[k] == grad[k], k


def test_node_ig_probe_metric(eng):
    eng.call("dir_diffmeans", {"name": "pr_rev", "pos_ctxs": ["a_TT", "a_TF"], "neg_ctxs": ["a_FT", "a_FF"], "layer": 2})
    m = {"probe": "pr_rev", "layer": 2}
    ig = eng.call("atp", {"src": "a_TT", "dst": "a_FT", "site": "head", "method": "ig", "metric": m})
    arr = np.load(ig["array"])
    assert np.all(arr[3] == 0)  # layer above the probe: no effect
    hs = eng.call("head_sweep", {"src": "a_TT", "dst": "a_FT", "metric": m})
    ex = np.load(hs["array"]).reshape(arr.shape)
    assert np.abs(arr[:3] - ex[:3]).max() < 0.1 * np.abs(ex[:3]).max() + 0.02


def test_explicit_receiver_above_probe_layer_is_an_error(eng):
    from interpctl.engine import LabError

    eng.call("dir_diffmeans", {"name": "pr_rev2", "pos_ctxs": ["a_TT"], "neg_ctxs": ["a_FT"], "layer": 2})
    m = {"probe": "pr_rev2", "layer": 2}
    with pytest.raises(LabError):  # path_patch raises here; atp must not silently drop the receiver
        eng.call("atp", {"src": "a_TT", "dst": "a_FT", "site": "edge", "senders": [[0, 0]],
                         "receivers": [[3, 0, "q"], [2, 0, "q"]], "metric": m})


def test_deterministic(eng):
    kw = {**BASE, "site": "edge", "method": "ig", "ig_steps": 4, "senders": [[0, 1], ["mlp", 0]]}
    assert eng.call("atp", kw)["edges"] == eng.call("atp", kw)["edges"]


def test_docstring_documents_edge_arguments(eng):
    # the agent sees only the op signature + docstring (help): edge args and outputs must be explained there
    doc = inspect.getdoc(eng.op_atp)
    for word in ("senders", "receivers", "sender_pos", "receiver_pos", "ig_steps", "edges", "path_sweep", "layers"):
        assert word in doc, word
