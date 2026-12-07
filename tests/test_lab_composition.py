"""Composition scores (mock Qwen3, CPU fp32): factored == explicit dense product, scale invariance, ordering."""

import numpy as np
import pytest
import torch

from interpctl._util import MOCK_MODEL


@pytest.fixture(scope="module")
def eng(tmp_path_factory):
    pytest.importorskip("transformers")
    from interpctl.engine import Engine

    try:
        return Engine(MOCK_MODEL, device="cpu", workdir=str(tmp_path_factory.mktemp("lab_comp")))
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")


def dense_score(eng, sender, receiver, kind, fold=True):
    """Explicit d x d construction straight from the HF modules (independent of the factored code)."""
    (la, ha), (lb, hb) = sender, receiver
    hd, d, H = eng.hd, eng.d, eng.H
    rep = H // eng.hf.config.num_key_value_heads
    A, B = eng.layers[la], eng.layers[lb]
    f = lambda w: w.detach().double()
    onesd, ones = torch.ones(d, dtype=torch.double), torch.ones(hd, dtype=torch.double)
    lnA, lnB = (f(A.input_layernorm.weight), f(B.input_layernorm.weight)) if fold else (onesd, onesd)
    qn, kn = (f(B.self_attn.q_norm.weight), f(B.self_attn.k_norm.weight)) if fold else (ones, ones)
    Wv_a = f(A.self_attn.v_proj.weight)[(ha // rep) * hd:(ha // rep + 1) * hd] * lnA
    Wo_a = f(A.self_attn.o_proj.weight)[:, ha * hd:(ha + 1) * hd]
    OV_a = Wo_a @ Wv_a  # d x d
    Wq = f(B.self_attn.q_proj.weight)[hb * hd:(hb + 1) * hd] * lnB * qn[:, None]
    Wk = f(B.self_attn.k_proj.weight)[(hb // rep) * hd:(hb // rep + 1) * hd] * lnB * kn[:, None]
    Wv_b = f(B.self_attn.v_proj.weight)[(hb // rep) * hd:(hb // rep + 1) * hd] * lnB
    Wo_b = f(B.self_attn.o_proj.weight)[:, hb * hd:(hb + 1) * hd]
    fro = torch.linalg.norm
    if kind == "q":  # s = (Wq OV y)^T (Wk x): matrix OV^T Wq^T Wk, normalised by ||Wq^T Wk|| ||OV||
        M, n = OV_a.T @ Wq.T @ Wk, fro(Wq.T @ Wk) * fro(OV_a)
    elif kind == "k":
        M, n = OV_a.T @ Wk.T @ Wq, fro(Wq.T @ Wk) * fro(OV_a)
    else:
        OV_b = Wo_b @ Wv_b
        M, n = OV_b @ OV_a, fro(OV_b) * fro(OV_a)
    return float(fro(M) / n)


def test_factored_equals_dense(eng):
    r = eng.call("composition", {"sender": "all", "receiver": "all", "top": 1000, "baseline": False})
    for k in "qkv":
        arr = np.load(r["kinds"][k]["array"])  # [n_recv, n_send] over all heads, row = l*H+h
        assert arr.shape == (eng.L * eng.H, eng.L * eng.H)
        n_valid = 0
        for (la, ha, lb, hb, s) in r["kinds"][k]["top"]:
            assert la < lb
            full = arr[lb * eng.H + hb, la * eng.H + ha]  # saved at full precision (the json is rounded to 4 digits)
            assert abs(full - dense_score(eng, (la, ha), (lb, hb), k)) < 1e-5
            assert abs(full - s) < 1e-4
            n_valid += 1
        # all L(L-1)/2 * H*H valid pairs are present, everything else nan
        assert n_valid == r["kinds"][k]["n_pairs"] == eng.H ** 2 * eng.L * (eng.L - 1) // 2
        assert np.isnan(arr).sum() == arr.size - n_valid
    # scores are normalised Frobenius ratios
    assert all(0 <= row[4] <= 1 + 1e-6 for k in "qkv" for row in r["kinds"][k]["top"])


def test_fold_norm_false_matches_dense(eng):
    with torch.no_grad():  # make the norm weights non-trivial so folding matters
        g = torch.Generator().manual_seed(1)
        saved = {}
        for l in range(eng.L):
            for m in (eng.layers[l].input_layernorm, eng.layers[l].self_attn.q_norm, eng.layers[l].self_attn.k_norm):
                saved[id(m)] = (m, m.weight.clone())
                m.weight.mul_(0.5 + torch.rand(m.weight.shape, generator=g) * 2)
    try:
        for fold in (True, False):
            r = eng.call("composition", {"sender": [0, 1], "receiver": [[2, 0], [3, 3]], "baseline": False, "fold_norm": fold})
            for k in "qkv":
                for (la, ha, lb, hb, s) in r["kinds"][k]["top"]:
                    assert abs(s - dense_score(eng, (la, ha), (lb, hb), k, fold)) < 1e-4
        a = eng.call("composition", {"sender": [0, 1], "receiver": [2, 0], "baseline": False, "fold_norm": True})["kinds"]["q"]["top"][0][-1]
        b = eng.call("composition", {"sender": [0, 1], "receiver": [2, 0], "baseline": False, "fold_norm": False})["kinds"]["q"]["top"][0][-1]
        assert abs(a - b) > 1e-3
    finally:
        with torch.no_grad():
            for m, w in saved.values():
                m.weight.copy_(w)


def test_scale_invariance(eng):
    before = eng.call("composition", {"sender": [1, 2], "receiver": [3, 1], "baseline": False})["kinds"]
    a = eng.layers[1].self_attn
    b = eng.layers[3].self_attn
    hd = eng.hd
    with torch.no_grad():
        saved = [(p, p.clone()) for p in (a.o_proj.weight, a.v_proj.weight, b.q_proj.weight, b.k_proj.weight, b.v_proj.weight,
                                         eng.layers[3].input_layernorm.weight)]
        a.o_proj.weight[:, 2 * hd:3 * hd] *= 7.0
        a.v_proj.weight *= 0.3
        b.q_proj.weight *= 11.0
        b.k_proj.weight *= 0.05
        b.v_proj.weight *= 3.0
        eng.layers[3].input_layernorm.weight *= 2.5
    try:
        after = eng.call("composition", {"sender": [1, 2], "receiver": [3, 1], "baseline": False})["kinds"]
    finally:
        with torch.no_grad():
            for p, w in saved:
                p.copy_(w)
    for k in "qkv":
        assert abs(before[k]["top"][0][-1] - after[k]["top"][0][-1]) < 1e-4, k


def test_ordering(eng):
    from interpctl.engine import LabError

    with pytest.raises(LabError):
        eng.call("composition", {"sender": [2, 0], "receiver": [1, 0]})
    with pytest.raises(LabError):
        eng.call("composition", {"sender": [2, 0], "receiver": [2, 1]})
    with pytest.raises(LabError):
        eng.call("composition", {"sender": 3, "receiver": 0})
    # sets: unordered pairs are dropped, ordered ones kept
    r = eng.call("composition", {"sender": [[0, 0], [3, 0]], "receiver": [[2, 1]], "kind": "q", "baseline": False})
    assert r["kinds"]["q"]["n_pairs"] == 1 and r["kinds"]["q"]["top"][0][:4] == [0, 0, 2, 1]
    # sender layer = receiver layer is not allowed either
    with pytest.raises(LabError):
        eng.call("composition", {"sender": 2, "receiver": 2})
    with pytest.raises(LabError):
        eng.call("composition", {"sender": "all", "receiver": "all", "kind": "x"})


def test_baseline_and_merged(eng):
    r = eng.call("composition", {"sender": "all", "receiver": 3, "top": 5})
    assert r["columns"][-2:] == ["z_random", "z_pairs"]
    for k in "qkv":
        top = r["kinds"][k]["top"]
        assert len(top) == 5 and top[0][4] >= top[-1][4]
        mu, sd = r["kinds"][k]["random_null"]["mean"], r["kinds"][k]["random_null"]["std"]
        assert abs(top[0][5] - (top[0][4] - mu) / sd) < 0.1  # mu, sd are rounded to 4 digits in the json
        assert top[0][6] is not None and top[0][6] > 0
    assert len(r["merged_top"]) == 5
    assert all(a[-1] >= b[-1] for a, b in zip(r["merged_top"], r["merged_top"][1:]))
    # a null of random matrices scores about sqrt(hd / d)-ish and well below 1
    assert all(0 < r["kinds"][k]["random_null"]["mean"] < 0.5 for k in "qkv")
    # deterministic
    assert eng.call("composition", {"sender": "all", "receiver": 3, "top": 5})["kinds"]["q"]["random_null"] == r["kinds"]["q"]["random_null"]


def test_planted_composition_scores_high(eng):
    # plant: make receiver L3H0's q-map read exactly what sender L1H0 writes -> its q score must be the top for that receiver
    la, ha, lb, hb = 1, 0, 3, 0
    hd = eng.hd
    A, B = eng.layers[la].self_attn, eng.layers[lb].self_attn
    names = [A.o_proj.weight, A.v_proj.weight, B.q_proj.weight, eng.layers[lb].input_layernorm.weight, eng.layers[la].input_layernorm.weight, B.q_norm.weight]
    saved = [p.clone() for p in names]
    try:
        with torch.no_grad():
            for m in (eng.layers[lb].input_layernorm, eng.layers[la].input_layernorm, B.q_norm):
                m.weight.fill_(1.0)
            Wo = A.o_proj.weight[:, ha * hd:(ha + 1) * hd]  # d x hd
            # B's q rows = pseudo-inverse of the sender's output basis
            B.q_proj.weight[hb * hd:(hb + 1) * hd] = torch.linalg.pinv(Wo) * 5.0
        r = eng.call("composition", {"sender": "all", "receiver": [3, 0], "kind": "q", "baseline": False})["kinds"]["q"]
        assert r["top"][0][:4] == [la, ha, lb, hb]
        assert r["top"][0][4] > 1.3 * r["top"][1][4]
    finally:
        with torch.no_grad():
            for p, w in zip(names, saved):
                p.copy_(w)


def test_head_qk(eng):
    # layer 0 reads token embeddings exactly: compare with real (eager) attention weights, with RoPE and offsets
    l, h = 0, 2
    toks = [" cd", " desk", " go"]
    ids = [eng._enc(t)[0] for t in toks]
    eng.hf.set_attn_implementation("eager")
    try:
        out = eng.hf(torch.tensor([ids]), output_attentions=True)
    finally:
        eng.hf.set_attn_implementation("sdpa")
    w = out.attentions[l][0, h].double()  # [T, T]
    # query at position 2: log w[2,0] - log w[2,1] = logit(offset 2, src tok0) - logit(offset 1, src tok1)
    f = lambda dst, src, off: eng.call("head_qk", {"layer": l, "head": h, "dst": [dst], "src": [src], "offset": off})["logits"][0][0]
    want = float(torch.log(w[2, 0]) - torch.log(w[2, 1]))
    got = f(toks[2], toks[0], 2) - f(toks[2], toks[1], 1)
    assert abs(want - got) < 1e-3
    want = float(torch.log(w[1, 0]) - torch.log(w[1, 1]))  # query pos 1: keys at offsets 1 and 0
    assert abs(want - (f(toks[1], toks[0], 1) - f(toks[1], toks[1], 0))) < 1e-3
    # dir items and matrix shape
    eng.call("dir_tokens", {"name": "yn", "a": " Yes", "b": " No"})
    r = eng.call("head_qk", {"layer": 2, "head": 1, "dst": [" cd", "dir:yn"], "src": [" desk", " go", "dir:yn"]})
    assert np.array(r["logits"]).shape == (2, 3)


def test_gqa_group_heads_differ_and_docstring(eng):
    """Query heads sharing a KV head still get different k and v scores (Wq_B / Wo_B are per query head)."""
    rep = eng.H // eng.hf.config.num_key_value_heads
    assert rep > 1
    r = eng.call("composition", {"sender": [0, 0], "receiver": [[3, 0], [3, 1]], "top": 10, "baseline": False})
    for k in "kv":
        arr = np.load(r["kinds"][k]["array"])
        a, b = arr[0, 0], arr[1, 0]
        assert abs(a - b) > 1e-4
        for hb, v in ((0, a), (1, b)):
            assert abs(v - dense_score(eng, (0, 0), (3, hb), k)) < 1e-5
    doc = type(eng).op_composition.__doc__
    assert "identical k/v" not in doc and "do not deduplicate" in doc
