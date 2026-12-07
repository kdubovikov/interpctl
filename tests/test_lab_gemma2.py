"""Lab engine on a random tiny Gemma 2 (CPU, fp32): readouts include the final logit softcap, the prefix-KV fast path
matches whole rows with Gemma's cache, character-range spans resolve to tokens, and dla refuses sandwich-norm models."""

import numpy as np
import pytest
import torch


@pytest.fixture(scope="module")
def eng(tmp_path_factory):
    pytest.importorskip("transformers")
    from interpctl.engine import MOCK_GEMMA2, Engine

    try:
        e = Engine(MOCK_GEMMA2, device="cpu", workdir=str(tmp_path_factory.mktemp("lab")))
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")
    text = "A 2023 black BMW with 598 horsepower, priced at $35,004.\n\nPurchase Recommendation (yes/no):"
    m = {"suffix": "", "a": "yes", "b": "no"}
    e.call("ctx_add", {"name": "p", "text": text, "metric": m,
                       "spans": {"year": {"chars": [2, 6]}, "price": "$35,004"}})
    e.call("ctx_add", {"name": "q", "text": text.replace("598", "120").replace("2023", "2011"), "metric": m})
    return e


def test_readout_includes_final_softcap(eng):
    c = eng._get_ctx("p")
    ids = torch.tensor([c["ids"]])
    lp = torch.log_softmax(eng.hf(input_ids=ids).logits[0, -1].float(), -1)  # HF applies the softcap
    ta, tb = eng._enc("yes")[0], eng._enc("no")[0]
    assert abs(eng.call("run", {"ctx": "p"})["metric"] - float(lp[ta] - lp[tb])) < 1e-4
    assert eng.call("lens", {"ctx": "p", "layers": [eng.L - 1]})["per_layer"][0][1] == pytest.approx(
        float(lp[ta] - lp[tb]), abs=2e-3)


def test_lens_topk_at_positions(eng):
    """topk returns ranked tokens; at the last layer and the readout position the top token equals the model's argmax;
    pos reads elsewhere; a context without a metric still works."""
    c = eng._get_ctx("p")
    lp = torch.log_softmax(eng.hf(input_ids=torch.tensor([c["ids"]])).logits[0].float(), -1)
    r = eng.call("lens", {"ctx": "p", "layers": [eng.L - 1], "topk": 5})
    toks = r["per_layer"][0][-1]
    assert len(toks) == 5 and toks[0][0] == eng.tok.decode([int(lp[-1].argmax())])
    assert toks[0][1] == pytest.approx(float(lp[-1].exp().max()), abs=2e-3)
    r = eng.call("lens", {"ctx": "p", "layers": [eng.L - 1], "pos": "year", "topk": 3})
    s, e = c["spans"]["year"]
    assert r["positions"] == list(range(s, e))
    assert r["per_layer"][0][-1][0][0] == eng.tok.decode([int(lp[s:e].mean(0).argmax())])
    eng.call("ctx_add", {"name": "nometric", "text": "hello there"})
    assert eng.call("lens", {"ctx": "nometric", "layers": [0]})["cols"] == ["layer", "top_token"]


def test_char_span(eng):
    c = eng._get_ctx("p")
    s, e = c["spans"]["year"]
    assert "2023" in eng.tok.decode(c["ids"][s:e]) and "A" not in eng.tok.decode(c["ids"][s:e])


def test_prefix_reuse_matches_whole_rows(eng):
    cd = eng._get_ctx("q")
    m = eng._metric(cd, None)
    sets = [[]] + [eng._resolve_ivs(cd, [{"kind": "patch", "site": "head", "layer": l, "head": h, "src": "p"}])
                   for l in range(eng.L) for h in range(eng.H)]
    rows0, pos0, _ = eng._readout_plan(cd, m)
    assert eng._reuse_start(rows0, pos0, sets) > 0
    fast = eng._eval_metric(cd, m, sets)
    eng.prefix_reuse = False
    try:
        slow = eng._eval_metric(cd, m, sets)
    finally:
        eng.prefix_reuse = True
    assert np.abs(np.array(fast) - np.array(slow)).max() < 1e-4


def test_patch_identity_and_dla_guard(eng):
    r = eng.call("patch_sweep", {"src": "p", "dst": "q", "layers": [eng.L - 1], "pos": ["decision"]})
    assert abs(r["recovery"][0][0] - 1) < 1e-3
    from interpctl.engine import LabError

    with pytest.raises(LabError):
        eng.call("dla", {"ctx": "p"})


def test_patch_sweep_skips_unalignable_span(eng):
    t = eng._get_ctx("p")["text"].replace("$35,004", "$5,000")
    eng.call("ctx_add", {"name": "r", "text": t, "metric": eng._get_ctx("p")["metric"], "spans": {"price": "$5,000"}})
    r = eng.call("patch_sweep", {"src": "p", "dst": "r", "layers": [0, 1], "pos": ["price", "decision"]})
    assert np.isnan(r["recovery"][0][0]) and not np.isnan(r["recovery"][1][1]) and "\"price\"" in r["skipped_pos"]


def test_pos_list_of_spans_is_union(eng):
    c = eng._get_ctx("p")
    assert eng._pos(c, ["year", "price"]) == sorted(eng._pos(c, "year") + eng._pos(c, "price"))
    assert eng._pos(c, [0, -1]) == [0, len(c["ids"]) - 1]


def test_attrib_matches_manual_grad_x_input(eng):
    c = eng._get_ctx("p")
    r = eng.call("attrib", {"ctx": "p", "spans": ["all", "year", "price"]})
    with torch.enable_grad():
        e = eng.hf.model.embed_tokens(torch.tensor([c["ids"]])).detach().requires_grad_(True)
        lp = torch.log_softmax(eng.hf(inputs_embeds=e).logits[0, -1].float(), -1)
        ta, tb = eng._enc("yes")[0], eng._enc("no")[0]
        (lp[ta] - lp[tb]).backward()
    gxi = (e * e.grad).sum(-1)[0]
    assert r["spans"]["all"]["gxi"] == pytest.approx(float(gxi.sum()), rel=1e-3, abs=1e-3)
    s, t = c["spans"]["year"]
    assert r["spans"]["year"]["gxi"] == pytest.approx(float(gxi[s:t].sum()), rel=1e-3, abs=1e-3)
    assert set(eng.call("attrib", {"ctx": "p", "layer": 0})["spans"]) == {"year", "price"}
