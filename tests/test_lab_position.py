"""Position remapping (ops_position.py) on the random tiny Qwen3 (CPU, fp32)."""

import numpy as np
import pytest
import torch

from interpctl._util import MOCK_MODEL
from ._ctx import two_by_two


@pytest.fixture(scope="module")
def eng(tmp_path_factory):
    pytest.importorskip("transformers")
    from interpctl.engine import Engine

    try:
        e = Engine(MOCK_MODEL, device="cpu", workdir=str(tmp_path_factory.mktemp("labpos")))
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")
    two_by_two(e, "b")       # obs_then_self, question baked in
    two_by_two(e, "c", order="self_then_obs")
    return e


def _direct_lp(eng, c, pos):
    """Independent computation: HF model on the plain ids with explicit position_ids; last-token log-probs."""
    ids = torch.tensor([[int(t) for t in c["ids"]]])
    out = eng.hf(input_ids=ids, attention_mask=torch.ones_like(ids), position_ids=torch.tensor([pos]))
    return torch.log_softmax(out.logits[0, -1].float(), -1)


def test_identity_remap_reproduces_metric_exactly(eng):
    r = eng.call("ctx_positions", {"name": "p_id", "base": "b_TF", "moves": []})
    assert r["default"] and r["runs"] == [[0, r["len"], 0]]
    assert r["metric_base"] == r["metric_remapped"]
    # explicit identity moves (a span onto itself, shift 0) go through the same path
    r = eng.call("ctx_positions", {"name": "p_id2", "base": "b_TF", "moves": [{"span": "obs", "to_span": "obs"}, {"span": "all", "shift": 0}]})
    assert r["default"]
    a, b = eng.call("run", {"ctx": "b_TF"}), eng.call("run", {"ctx": "p_id2"})
    assert a["metric"] == b["metric"] and a["top_next"] == b["top_next"]
    # ids are tagged (the remap machinery is exercised) yet the same tokens
    assert [int(t) for t in eng.ctx["p_id2"]["ids"]] == eng.ctx["b_TF"]["ids"]
    assert type(eng.ctx["p_id2"]["ids"][0]).__name__ == "_Tok"


def test_uniform_shift_is_invisible(eng):
    base = eng.call("compare", {"ctxs": [f"b_{c}" for c in ("TT", "TF", "FT", "FF")]})["metric"]
    for k in (5, 1000):
        for cell in ("TT", "TF", "FT", "FF"):
            r = eng.call("ctx_positions", {"name": f"p_sh_{cell}", "base": f"b_{cell}", "moves": [{"span": "all", "shift": k}]})
            assert not r["default"] and r["min_position"] == k
            assert abs(r["metric_remapped"] - base[f"b_{cell}"]) < 2e-3
    # logits at the decision token agree too (RoPE depends on offsets only)
    a, b = eng.call("run", {"ctx": "b_TT", "topk": 5}), eng.call("run", {"ctx": "p_sh_TT", "topk": 5})
    assert [t for t, _ in a["top_next"]] == [t for t, _ in b["top_next"]]
    assert np.allclose([v for _, v in a["top_next"]], [v for _, v in b["top_next"]], atol=2e-3)


def test_nonuniform_remap_reaches_attention(eng):
    r = eng.call("ctx_positions", {"name": "p_sw", "base": "b_TF", "moves": [{"swap": ["obs", "self"], "align": "end"}]})
    assert abs(r["metric_remapped"] - r["metric_base"]) > 1e-4
    far = eng.call("ctx_positions", {"name": "p_far", "base": "b_TF", "moves": [{"span": "obs", "shift": 400}]})
    assert far["metric_remapped"] != far["metric_base"]  # positions matter: not an invisible relabelling
    # exact planted check: our op == HF forward on the same ids with explicit position_ids
    c, pos = eng.ctx["p_sw"], eng.ctx["p_sw"]["position_ids"]
    lp = _direct_lp(eng, c, pos)
    top = eng.call("run", {"ctx": "p_sw", "topk": 3})["top_next"]
    for tok, v in top:
        assert abs(float(lp[eng._enc(tok)[0]]) - v) < 1e-4
    # and that differs from the plain run's top logprobs
    plain = _direct_lp(eng, c, list(range(len(c["ids"]))))
    assert float((lp - plain).abs().max()) > 1e-3
    # the metric equals the one computed from direct HF log-probs on (a, b)
    ta, tb = eng._enc(" Yes")[0], eng._enc(" No")[0]
    assert abs(float(lp[ta] - lp[tb]) - r["metric_remapped"]) < 1e-4
    # causal order unchanged: dropping the (remapped) tail of the sequence leaves earlier positions' outputs alone
    ids = torch.tensor([[int(t) for t in c["ids"]]])
    full = eng.hf(input_ids=ids, attention_mask=torch.ones_like(ids), position_ids=torch.tensor([pos])).logits[0]
    cut = eng.hf(input_ids=ids[:, :-3], attention_mask=torch.ones_like(ids[:, :-3]), position_ids=torch.tensor([pos[:-3]])).logits[0]
    assert float((full[:-3] - cut).abs().max()) < 1e-3


def test_moves_semantics(eng):
    eng.call("ctx_add", {"name": "m", "text": "aa bb cc dd ee ff gg hh ii jj kk ll", "spans": {"x": [1, 3], "y": [5, 10], "z": [10, 11]}})
    n = len(eng.ctx["m"]["ids"])
    assert n == 12
    P = lambda mv, base="m": eng.call("ctx_positions", {"name": "m2", "base": base, "moves": mv}) and eng.ctx["m2"]["position_ids"]  # noqa: E731
    ar = list(range(n))
    assert P([{"span": "x", "shift": 10}]) == [0, 11, 12] + ar[3:]
    assert P([{"span": "x", "shift": -1}]) == [0, 0, 1] + ar[3:]
    # equal lengths: swap
    eng.call("ctx_add", {"name": "m3", "text": "aa bb cc dd ee ff gg hh", "spans": {"x": [1, 3], "y": [5, 7]}})
    assert P([{"swap": ["x", "y"]}], "m3") == [0, 5, 6, 3, 4, 1, 2, 7]
    # to_span, shorter -> longer, align end: x (2 tokens) gets the LAST two positions of y (5 tokens: 5..9)
    assert P([{"span": "x", "to_span": "y"}]) == [0, 8, 9] + ar[3:]
    assert P([{"span": "x", "to_span": "y", "align": "start"}]) == [0, 5, 6] + ar[3:]
    # longer -> shorter: y (5 tokens) onto x (positions 1,2): end-aligned, the extra front tokens extrapolate backwards
    assert P([{"span": "y", "to_span": "x"}]) == ar[:5] + [-2, -1, 0, 1, 2] + ar[10:]
    assert P([{"span": "y", "to_span": "x", "align": "start"}]) == ar[:5] + [1, 2, 3, 4, 5] + ar[10:]
    # moves compose in order, each reading the previous result
    assert P([{"span": "x", "shift": 100}, {"span": "z", "to_span": "x", "align": "start"}]) == [0, 101, 102] + ar[3:10] + [101, 11]
    # shows
    s = eng.call("ctx_positions_show", {"name": "m2"})
    assert s["non_monotonic"] and s["repeated_ids"] >= 1 and s["spans"]["x"]["pos_first"] == 101
    s0 = eng.call("ctx_positions_show", {"name": "m"})
    assert s0["default"] and not s0["non_monotonic"] and s0["repeated_ids"] == 0


def test_move_errors(eng):
    for mv in ([{"span": "nope", "shift": 1}], [{"span": "obs"}], [{"shift": 1}], [{"swap": ["obs"]}], [{"span": "obs", "shift": 1.5}],
               [{"span": "obs", "to_span": "self", "align": "mid"}], [{"swap": ["obs", "obs"]}], [{"span": "obs", "shift": 1, "to_span": "self"}],
               ["obs"], [{"span": "obs", "shift": 1, "bogus": 2}]):
        with pytest.raises(Exception):
            eng.call("ctx_positions", {"name": "p_err", "base": "b_TT", "moves": mv})
    with pytest.raises(Exception):
        eng.call("ctx_positions", {"name": "p_err", "base": "nope", "moves": []})


def test_patching_across_remapped_and_plain(eng):
    eng.call("ctx_positions", {"name": "p_x", "base": "b_TF", "moves": [{"swap": ["obs", "self"]}]})
    # patch maps positions by token index: src = remapped, dst = plain. Patching the decision residual at the last layer
    # (the logits only see it) reproduces the source metric exactly.
    L = eng.L - 1
    r = eng.call("patch_sweep", {"src": "p_x", "dst": "b_TF", "layers": [L], "pos": ["decision"]})
    assert abs(r["recovery"][0][0] - 1) < 1e-4
    assert abs(r["m_src"] - r["m_dst"]) > 1e-3
    # ... and the other way round
    r = eng.call("patch_sweep", {"src": "b_TF", "dst": "p_x", "layers": [L], "pos": ["decision"]})
    assert abs(r["recovery"][0][0] - 1) < 1e-4
    # the patched value is the source's activation at the same TOKEN index, taken from the remapped run
    iv = {"kind": "patch", "site": "resid", "layer": 1, "pos": "obs", "src": "p_x"}
    res = eng._resolve_ivs(eng.ctx["b_TF"], [iv])[0]
    s, e = eng.ctx["b_TF"]["spans"]["obs"]
    assert torch.equal(res["val"].cpu(), eng._cached("p_x", "resid", 1)[s:e])
    assert not torch.allclose(eng._cached("p_x", "resid", 1)[s:e], eng._cached("b_TF", "resid", 1)[s:e], atol=1e-5)
    # identity remap as source, plain destination: the full layer-0 patch recovers (same positions, same activations)
    eng.call("ctx_positions", {"name": "p_i", "base": "b_TF", "moves": []})
    r = eng.call("patch_sweep", {"src": "p_i", "dst": "b_TT", "layers": [0], "pos": ["all"]})
    assert r["m_dst"] != r["m_src"] and abs(r["recovery"][0][0] - 1) < 5e-2  # baked question: suffix-free, so ~exact
    # head_sweep / atp / attn / qk_attrib run on remapped contexts
    eng.call("head_sweep", {"src": "b_TT", "dst": "p_x", "heads": [[2, 0], [3, 1]]})
    eng.call("atp", {"src": "b_TT", "dst": "p_x", "site": "head"})
    eng.call("attn", {"ctx": "p_x", "layers": [2], "spans": ["obs", "self"]})


def test_atp_and_attn_see_positions(eng):
    # identity remap: atp (which calls the model through _pad directly) equals the plain context's
    eng.call("ctx_positions", {"name": "p_i", "base": "b_FT", "moves": []})
    a = eng.call("atp", {"src": "b_TT", "dst": "b_FT", "site": "head"})
    b = eng.call("atp", {"src": "b_TT", "dst": "p_i", "site": "head"})
    assert a["top"] == b["top"]
    # a real remap changes atp's gradient pass and the attention pattern
    eng.call("ctx_positions", {"name": "p_s", "base": "b_FT", "moves": [{"swap": ["obs", "self"]}]})
    c = eng.call("atp", {"src": "b_TT", "dst": "p_s", "site": "head"})
    assert c["m_dst"] != a["m_dst"] and c["top"] != a["top"]
    A0 = np.load(eng.call("attn", {"ctx": "b_FT", "layers": [1, 2]})["array"])
    A1 = np.load(eng.call("attn", {"ctx": "p_s", "layers": [1, 2]})["array"])
    assert np.abs(A0 - A1).max() > 1e-3
    # eager attention (op_attn) with an identity remap equals plain
    A2 = np.load(eng.call("attn", {"ctx": "p_i", "layers": [1, 2]})["array"])
    assert np.abs(A0 - A2).max() < 1e-5


def test_qk_attrib_uses_remapped_rope(eng):
    eng.call("ctx_positions", {"name": "p_q", "base": "b_TT", "moves": [{"swap": ["obs", "self"]}]})
    r0 = eng.call("qk_attrib", {"ctx": "b_TT", "layer": 3, "head": 1, "contrast": ["obs", "self"], "top": 1})
    r1 = eng.call("qk_attrib", {"ctx": "p_q", "layer": 3, "head": 1, "contrast": ["obs", "self"], "top": 1})
    assert r0 != r1


def test_generation_uses_positions(eng):
    eng.call("ctx_positions", {"name": "p_g", "base": "b_TF", "moves": [{"swap": ["obs", "self"]}]})
    c = eng.ctx["p_g"]
    pos, ids = list(c["position_ids"]), [int(t) for t in c["ids"]]
    exp = []
    for k in range(3):  # reference greedy decoding without a KV cache, explicit position_ids; new tokens continue at last id + 1
        x = torch.tensor([ids + exp])
        pp = pos + [pos[-1] + 1 + j for j in range(len(exp))]
        lg = eng.hf(input_ids=x, attention_mask=torch.ones_like(x), position_ids=torch.tensor([pp])).logits[0, -1]
        exp.append(int(lg.argmax()))
    assert eng.call("run", {"ctx": "p_g", "generate": 3})["generation"] == eng.tok.decode(exp)
    # a uniform shift leaves the (plain-context) generation unchanged
    eng.call("ctx_positions", {"name": "p_gs", "base": "b_TF", "moves": [{"span": "all", "shift": 300}]})
    assert eng.call("run", {"ctx": "p_gs", "generate": 3})["generation"] == eng.call("run", {"ctx": "b_TF", "generate": 3})["generation"]


def test_mixed_batch_padding(eng):
    # rows of different lengths, one remapped, in one _forward: same as separate calls (right padding, per-row positions)
    eng.call("ctx_positions", {"name": "p_b", "base": "b_TF", "moves": [{"swap": ["obs", "self"]}]})
    rows = [eng.ctx["p_b"]["ids"], eng.ctx["b_TT"]["ids"][:-4], eng.ctx["b_FF"]["ids"]]
    lp, _ = eng._forward(rows, [[], [], []])
    for i, r in enumerate(rows):
        one, _ = eng._forward([r], [[]])
        assert float((lp[i] - one[0]).abs().max()) < 1e-4
    # a metric readout suffix continues from the last context position + 1 (equals explicit position ids)
    eng.call("ctx_add", {"name": "u", "text": "aa bb cc dd ee ff gg hh ii jj", "spans": {"x": [1, 3], "y": [5, 7]},
                         "metric": {"suffix": " kk ll", "a": " mm", "b": " nn"}})
    eng.call("ctx_positions", {"name": "u2", "base": "u", "moves": [{"span": "x", "shift": 20}, {"span": "all", "shift": 3}]})
    ids = eng.ctx["u"]["ids"] + eng._enc(" kk ll")
    pos = eng.ctx["u2"]["position_ids"]
    pos = pos + [pos[-1] + 1, pos[-1] + 2]
    x = torch.tensor([ids])
    lg = torch.log_softmax(eng.hf(input_ids=x, attention_mask=torch.ones_like(x), position_ids=torch.tensor([pos])).logits[0, -1].float(), -1)
    ma = eng.call("run", {"ctx": "u2", "topk": 1})
    ta, tb = eng._enc(" mm")[0], eng._enc(" nn")[0]
    assert abs(ma["metric"] - float(lg[ta] - lg[tb])) < 1e-3


def _ref_greedy(eng, c, n):
    pos, ids, exp = list(c["position_ids"]), [int(t) for t in c["ids"]], []
    for _ in range(n):
        x = torch.tensor([ids + exp])
        pp = pos + [pos[-1] + 1 + j for j in range(len(exp))]
        exp.append(int(eng.hf(input_ids=x, attention_mask=torch.ones_like(x), position_ids=torch.tensor([pp])).logits[0, -1].argmax()))
    return exp


def test_op_generate_uses_positions(eng):
    """Regression: op_generate (ops_trace.py) builds its own tensors; it used to fall back to arange positions silently."""
    eng.call("ctx_positions", {"name": "p_og", "base": "b_TF", "moves": [{"swap": ["obs", "self"]}, {"span": "all", "shift": 7}]})
    c = eng.ctx["p_og"]
    ab = {"a": " Yes", "b": " No"}
    # step 0 of the per-step metric = the context metric of run(), which uses explicit positions (planted: != plain value)
    r = eng.call("generate", {"ctx": "p_og", "n": 4, "every_step": False, "metric_each_step": ab})
    plain = eng.call("generate", {"ctx": "b_TF", "n": 4, "every_step": False, "metric_each_step": ab})
    x = torch.tensor([[int(t) for t in c["ids"]]])
    lp = torch.log_softmax(eng.hf(input_ids=x, attention_mask=torch.ones_like(x), position_ids=torch.tensor([c["position_ids"]])).logits[0, -1].float(), -1)
    ta, tb = eng._enc(" Yes")[0], eng._enc(" No")[0]
    assert abs(r["metric_each_step"][0] - float(lp[ta] - lp[tb])) < 1e-4
    assert abs(r["metric_each_step"][0] - plain["metric_each_step"][0]) > 1e-4  # positions reached attention
    # the generated tokens (every step, prefill and decode) equal the explicit-position reference, and run(generate=N)
    exp = eng.tok.decode(_ref_greedy(eng, c, 4))
    assert r["text"] == exp == eng.call("run", {"ctx": "p_og", "generate": 4})["generation"]
    assert eng.call("generate", {"ctx": "p_og", "n": 4, "every_step": True})["text"] == exp
    # later decode steps continue at last position + 1: per-step metrics equal the reference at every step
    ids, pos = [int(t) for t in c["ids"]], list(c["position_ids"])
    for k in range(1, 3):
        xx = torch.tensor([ids + [t for t in _ref_greedy(eng, c, k)]])
        pp = pos + [pos[-1] + 1 + j for j in range(k)]
        l2 = torch.log_softmax(eng.hf(input_ids=xx, attention_mask=torch.ones_like(xx), position_ids=torch.tensor([pp])).logits[0, -1].float(), -1)
        assert abs(r["metric_each_step"][k] - float(l2[ta] - l2[tb])) < 1e-4
    # a PLAIN context with the very same tokens is not affected by the scope (and the scope is released afterwards)
    assert eng._pos_scope is None
    assert eng.call("generate", {"ctx": "b_TF", "n": 4, "every_step": False, "metric_each_step": ab}) == plain
    # uniform shift: invisible
    eng.call("ctx_positions", {"name": "p_og2", "base": "b_TF", "moves": [{"span": "all", "shift": 300}]})
    s = eng.call("generate", {"ctx": "p_og2", "n": 4, "every_step": False, "metric_each_step": ab})
    assert s["text"] == plain["text"] and np.allclose(s["metric_each_step"], plain["metric_each_step"], atol=2e-3)


def test_op_generate_help_and_signature_survive_wrapping(eng):
    import inspect

    h = eng.ops_help()
    assert "(ctx: 'str'" in h["generate"] and "ctx" in h["trace"] and "every_step=False" in h["generate"]
    assert "ctx" in inspect.signature(eng.op_generate).parameters
    assert "every_step=False" in eng.op_generate.__doc__


def test_op_trace_ctx_uses_positions(eng):
    pytest.importorskip("nnsight")
    eng.allow_trace = True
    eng.call("ctx_positions", {"name": "p_tr", "base": "b_TF", "moves": [{"swap": ["obs", "self"]}, {"span": "all", "shift": 7}]})
    code = "out = eng.hf(input_ids=input_ids, use_cache=False)\nresult = torch.log_softmax(out.logits[0, -1].float(), -1)[:5].tolist()"
    for nm in ("p_tr", "b_TF"):
        c = eng.ctx[nm]
        pos = c.get("position_ids") or list(range(len(c["ids"])))
        x = torch.tensor([[int(t) for t in c["ids"]]])
        ref = torch.log_softmax(eng.hf(input_ids=x, attention_mask=torch.ones_like(x), position_ids=torch.tensor([pos])).logits[0, -1].float(), -1)[:5]
        got = eng.call("trace", {"code": code, "ctx": nm})["result"]
        assert np.allclose(got, ref.tolist(), atol=1e-4)
