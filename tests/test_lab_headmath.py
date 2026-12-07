"""The head-internal ops (qk_attrib, head_sources, head_qk, composition, das) on Qwen3, Llama and Gemma-2 (CPU, fp32),
checked against what the model itself computes (support.model_logits: the tensors entering the model's own eager softmax
and softcap tanh, and its attention weights), on mocks made harder than the defaults so every family-specific piece is
exercised: random RMSNorm weights everywhere (Gemma stores 1 + w; Qwen3 q_norm / k_norm), Llama with llama3 rope scaling and
attention biases (q/k/v/o), Gemma-2 with a sliding window of 5 tokens on its local layers (contexts are ~20 tokens) and an
attention logit softcap of 1.0 (pre- and post-cap logits differ by O(1)), plus its query_pre_attn_scalar scale and sandwich
norms."""

import math

import pytest
import torch

pytest.importorskip("transformers")
from interpctl import support  # noqa: E402
from interpctl.engine import LabError  # noqa: E402

FAMS = ("qwen3", "llama", "gemma2")
WINDOW, CAP = 5, 1.0
REL = 1e-5  # summed components vs the model's logit, relative (to max(1, |logit|))


def _perturb(e, seed=1):
    g = torch.Generator().manual_seed(seed)
    for _, m in e.hf.named_modules():
        w = getattr(m, "weight", None)
        if "Norm" in type(m).__name__ and w is not None:
            w.data += 0.3 * torch.randn(w.shape, generator=g).to(w.dtype)
        b = getattr(m, "bias", None)
        if isinstance(m, torch.nn.Linear) and b is not None:
            b.data += 0.5 * torch.randn(b.shape, generator=g).to(b.dtype)


def _llama(d):
    from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

    from interpctl._util import MOCK_TOKENIZER

    tok = AutoTokenizer.from_pretrained(MOCK_TOKENIZER)
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=16, max_position_embeddings=4096, tie_word_embeddings=False,
                      attention_bias=True, pad_token_id=tok.pad_token_id,
                      rope_parameters={"rope_type": "llama3", "rope_theta": 500000.0, "factor": 8.0, "low_freq_factor": 1.0,
                                       "high_freq_factor": 4.0, "original_max_position_embeddings": 64})
    LlamaForCausalLM(cfg).save_pretrained(d)
    tok.save_pretrained(d)
    return str(d)


@pytest.fixture(scope="module")
def engines(tmp_path_factory):
    from interpctl._util import MOCK_MODEL
    from interpctl.engine import MOCK_GEMMA2, Engine

    out = {}
    try:
        for fam in FAMS:
            wd = str(tmp_path_factory.mktemp(f"hm_{fam}"))
            model = {"qwen3": MOCK_MODEL, "gemma2": MOCK_GEMMA2, "llama": None}[fam] or _llama(tmp_path_factory.mktemp("llama3"))
            e = Engine(model, device="cpu", dtype="float32", workdir=wd)
            _perturb(e)
            if fam == "gemma2":
                e.hf.config.sliding_window, e.hf.config.attn_logit_softcapping = WINDOW, CAP
                for lay in e.layers:
                    lay.self_attn.attn_logit_softcapping = CAP
                    lay.self_attn.q_proj.weight.data *= 6  # random logits are ~0.05: make them O(1), where the cap bends
                    lay.self_attn.k_proj.weight.data *= 6
                    if lay.self_attn.sliding_window:
                        lay.self_attn.sliding_window = WINDOW
            support.setup(e)
            out[fam] = e
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")
    return out


def _ids(e):
    return e._get_ctx("p")["ids"]


def test_mocks_exercise_the_family_features(engines):
    e = engines["llama"]
    assert e.hf.config.rope_parameters["rope_type"] == "llama3" and e.layers[0].self_attn.o_proj.bias is not None
    ref = type(e.hf.model.rotary_emb)(e.hf.config.__class__(**{**e.hf.config.to_dict(), "rope_parameters": {
        "rope_type": "default", "rope_theta": 500000.0}}))
    pos = torch.arange(8)[None]
    assert (e.hf.model.rotary_emb(torch.zeros(1), pos)[0] - ref(torch.zeros(1), pos)[0]).abs().max() > 1e-3  # scaling matters
    g = engines["gemma2"]
    T = len(_ids(g))
    assert T > 3 * WINDOW and [bool(lay.self_attn.sliding_window) for lay in g.layers] == [True, False, True, False]
    gt = support.model_logits(g, _ids(g), 0)
    assert int((~gt["allowed"][0]).sum()) > T * (T + 1) // 2 - T  # the window masks most of the causal triangle
    assert float((gt["pre"] - gt["logits"])[gt["allowed"]].abs().max()) > 0.1  # the softcap is far from the identity
    for fam in FAMS:  # head_math is on for all three
        assert engines[fam].arch.flags.head_math


@pytest.mark.parametrize("fam", FAMS)
def test_qk_attrib_components_sum_to_the_models_logits(engines, fam):
    """Every key its own group, one query (the last token): score and the sums of both sides = the model's pre-softcap
    logit, 'other' ~ 0 (the components cover the residual: Gemma's scaled embedding and post-norm writes), mass = the model's
    attention weight, masked keys (causal / sliding window) None. Recomputed softmax = eager weights (verify)."""
    e = engines[fam]
    ids = _ids(e)
    T = len(ids)
    worst = {"score": 0.0, "mass": 0.0, "other": 0.0}
    for layer in range(e.L):
        gt = support.model_logits(e, ids, layer)
        for head in (0, e.H - 1):
            with torch.inference_mode():
                r = e.op_qk_attrib("p", layer, head, query=T - 1, keys=list(range(T)), detail=True, top=10 ** 6, verify=True)
            assert r["recon"]["attn_max_abs_err"] < 1e-6
            n_masked = 0
            for k in range(T):
                g = r["groups"][f"pos{k}"]
                if not gt["allowed"][head, T - 1, k]:
                    n_masked += 1
                    assert g["score"] is None and g["mass"] is None
                    continue
                ref, den = float(gt["pre"][head, T - 1, k]), max(1.0, abs(float(gt["pre"][head, T - 1, k])))
                for side in ("query_side", "key_side"):
                    v = {x["comp"]: x["value"] for x in g[side]}
                    worst["score"] = max(worst["score"], abs(sum(v.values()) - ref) / den)
                    worst["other"] = max(worst["other"], abs(v["other"]) / den)
                    assert abs(sum(g["by_kind"][side].values()) - ref) / den < REL
                    if fam == "llama":
                        assert "bias" in v and (layer == 0 or f"L{layer - 1}Obias" in v)
                worst["score"] = max(worst["score"], abs(g["score"] - ref) / den)
                worst["mass"] = max(worst["mass"], abs(g["mass"] - float(gt["weights"][head, T - 1, k])))
            assert n_masked == int((~gt["allowed"][head, T - 1, :]).sum())
            if fam == "gemma2" and e.layers[layer].self_attn.sliding_window:
                assert n_masked == T - WINDOW and r["sliding_window"] == WINDOW
    assert worst["score"] < REL and worst["mass"] < 1e-6 and worst["other"] < REL, worst


@pytest.mark.parametrize("fam", FAMS)
def test_qk_attrib_contrast_identities(engines, fam):
    """Softmax target: log_mass_ratio = weighted_delta + softcap_term + entropy_term (Gemma: softcap_term != 0); the
    attributed deltas sum to their totals; masses = the model's attention."""
    e = engines[fam]
    T = len(_ids(e))
    a, b = [T - 4, T - 3], [T - 2]
    for layer in (0, e.L - 1):
        gt = support.model_logits(e, _ids(e), layer)
        with torch.inference_mode():
            r = e.op_qk_attrib("p", layer, 1, query=[T - 2, T - 1], contrast=[a, b], detail=True, top=10 ** 6)
        sm = r["contrast"]["softmax"]
        lhs = sm["weighted_delta"] + sm.get("softcap_term", 0.0) + sm["entropy_term"]
        assert abs(lhs - sm["log_mass_ratio"]) < 1e-5
        assert abs(sum(x["value"] for x in sm["query_side"]) - sm["delta"]) < 1e-5
        assert abs(sum(x["value"] for x in sm["key_side"]) - sm["delta"]) < 1e-5
        assert ("softcap_term" in sm) is (fam == "gemma2")
        if fam == "gemma2":
            assert abs(sm["softcap_term"]) > 1e-3 and r["softcap"]["cap"] == CAP
        W = gt["weights"][1]
        ma = float(sum(W[q, a].sum() for q in (T - 2, T - 1)) / 2)
        assert abs(sm["mass_a"] - ma) < 1e-6
        # per query, the model's own log mass ratio
        lmr = sum(math.log(float(W[q, a].sum()) / float(W[q, b].sum())) for q in (T - 2, T - 1)) / 2
        assert abs(sm["log_mass_ratio"] - lmr) < 1e-5


def test_qk_attrib_refuses_spans_outside_the_window(engines):
    e = engines["gemma2"]
    with pytest.raises(LabError, match="sliding window"):
        e.op_qk_attrib("p", 0, 0, query=len(_ids(e)) - 1, contrast=[[0, 1], [2, 3]])


@pytest.mark.parametrize("fam", FAMS)
def test_head_sources_weights_are_the_models_attention(engines, fam):
    e = engines[fam]
    ids = _ids(e)
    T = len(ids)
    for layer in range(e.L):
        W = support.model_logits(e, ids, layer)["weights"]
        for head in (0, e.H - 1):
            with torch.inference_mode():
                r = e.op_head_sources("p", layer, head, top=T)
            t = r["totals"]
            assert t["z_rel_err"] < 1e-5 and t["contrib_rel_err"] < 1e-5 and abs(t["weight_sum"] - 1) < 1e-5
            assert len(r["tokens"]) == T
            assert max(abs(x["weight"] - float(W[head, T - 1, x["pos"]])) for x in r["tokens"]) < 1e-6
            if fam == "gemma2":
                assert t["dla"] is None and all(x["dla"] is None for x in r["tokens"]) and r["notes"]
                if e.layers[layer].self_attn.sliding_window:
                    assert sum(x["weight"] == 0 for x in r["tokens"]) == T - WINDOW
            else:
                assert abs(t["dla"] - t["dla_actual"]) < 1e-5


@pytest.mark.parametrize("fam", FAMS)
def test_head_qk_is_the_models_layer0_logit(engines, fam):
    e = engines[fam]
    dst, src = [" red", " apple", " box"], [" key", " red", " table"]
    for off in (1, 2, 4):
        for head in range(e.H):
            with torch.inference_mode():
                r = e.op_head_qk(0, head, dst=dst, src=src, offset=off)
            for i, dt in enumerate(dst):
                for j, st in enumerate(src):
                    gt = support.model_logits(e, [e._enc(st)[0]] + [e._enc(" the")[0]] * (off - 1) + [e._enc(dt)[0]], 0)
                    ref = float(gt["pre"][head, off, 0])
                    assert abs(r["logits"][i][j] - ref) <= REL * max(1, abs(ref))
                    if fam == "gemma2":
                        assert abs(r["logits_softcapped"][i][j] - float(gt["logits"][head, off, 0])) <= REL * max(1, abs(ref))
    if fam == "gemma2":
        with pytest.raises(LabError, match="sliding-window"):
            e.op_head_qk(0, 0, dst=dst, src=src, offset=WINDOW)
        e.op_head_qk(1, 0, dst=dst, src=src, offset=WINDOW)  # a global layer: no window


@pytest.mark.parametrize("fam", FAMS)
def test_composition_folds_match_the_model(engines, fam):
    e = engines[fam]
    ok, msg = support._id_composition(e, {}, None)
    assert ok, msg
    with torch.inference_mode():
        a, b = e.op_composition(top=5, baseline=False), e.op_composition(top=5, baseline=False, fold_norm=False)
    sa = [r[-1] for k in "qkv" for r in a["kinds"][k]["top"]]
    assert all(0 <= x <= 1 for x in sa) and sa != [r[-1] for k in "qkv" for r in b["kinds"][k]["top"]]


@pytest.mark.parametrize("fam", FAMS)
@pytest.mark.parametrize("pos", ["x", "decision", "before:x"])
def test_das_training_path_equals_the_engine(engines, fam, pos):
    """The hand-written tail (layers above `layer`, Gemma: softcap / window / sandwich norms) vs the engine forward: no
    interchange, the full residual patch and a random 3-dim subspace interchange, at layer 0 and layer 1."""
    e = engines[fam]
    cd, cs = e._get_ctx("q"), e._get_ctx("p")
    m = e._metric(cd, support.M)
    Q = torch.linalg.qr(torch.randn(e.d, 3, generator=torch.Generator().manual_seed(0))).Q
    for l in (0, 1):
        with torch.inference_mode():
            plan = e._das_plan(cd, cs, m, l, pos)
            got = [float(e._plan_values([plan], l, B)[0]) for B in (torch.zeros(e.d, 1), torch.eye(e.d), Q)]
        ivs = [[], e._resolve_ivs(cd, [{"kind": "patch", "site": "resid", "src": "p", "layer": l, "pos": pos}]),
               e._resolve_ivs(cd, [{"kind": "subpatch", "src": "p", "layer": l, "pos": pos, "dirs": [Q[:, i] for i in range(3)]}])]
        ref = e._eval_metric(cd, m, ivs)
        assert max(abs(x - y) for x, y in zip(got, ref)) < 1e-5, (got, ref)  # observed <= 1e-6
        if pos == "decision":
            assert abs(ref[1] - ref[0]) > 1e-4  # the full patch moves the metric (the identity is not vacuous)


def test_das_runs_and_its_identity_holds(engines):
    e = engines["gemma2"]
    r = e.call("das", {"name": "hm", "pairs": [["p", "q"], ["p2", "q2"]], "layer": 1, "pos": "x", "steps": 3, "n_random": 1})
    ok, msg = support._id_das(e, {}, r)
    assert ok, msg


def test_hybrid_keeps_its_behaviour(tmp_path):
    """Qwen3.5 (hf_linear hybrid): the four weight / q-k ops stay refused; head_sources keeps its kvmask path."""
    try:
        e = support.engine_for("qwen35_hybrid", str(tmp_path))
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")
    support.setup(e)
    assert not e.arch.flags.head_math
    for op, args in (("composition", {}), ("head_qk", {"layer": 1, "head": 0, "dst": [" a"], "src": [" b"]}),
                     ("qk_attrib", {"ctx": "p", "layer": 1, "head": 0}), ("das", {"name": "d", "pairs": [["p", "q"]], "layer": 0})):
        with pytest.raises(LabError, match="HF attention interface"):
            e.call(op, args)
    r = e.call("head_sources", {"ctx": "p", "layer": 1, "head": 0, "precision": "full"})
    assert r["totals"]["z_rel_err"] < 1e-4
