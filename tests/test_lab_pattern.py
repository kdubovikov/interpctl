"""head_part_patch on the random tiny Qwen3 (CPU, fp32): exactness identities between the part patches, head_sweep
and a hand computation. Ops are called through op_* under inference_mode (Engine.call rounds to 4 decimals, and the
mock model's metric differences are ~1e-4)."""

import pytest
import torch

from interpctl import ops_pattern as op

from interpctl._util import MOCK_MODEL
from ._ctx import two_by_two

HEADS = [[1, 0], [2, 1], [3, 2], [3, 3]]
TOL = 2e-6  # fp32 metric deltas are ~1e-4 here, so this is ~1% of the signal


@pytest.fixture(scope="module")
def eng(tmp_path_factory):
    pytest.importorskip("transformers")
    from interpctl.engine import Engine

    try:
        e = Engine(MOCK_MODEL, device="cpu", workdir=str(tmp_path_factory.mktemp("lab_pp")))
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")
    two_by_two(e, "b")
    return e


def hpp(eng, **kw):
    with torch.inference_mode():
        return eng.op_head_part_patch(**kw)


def sweep(eng, **kw):
    with torch.inference_mode():
        return eng.op_head_sweep(**kw)


def test_custom_attention_matches_sdpa_baseline(eng):
    r = hpp(eng, src="b_TT", dst="b_FT", heads=[[1, 0]], parts=["output"])
    assert abs(r["attn_impl_gap"]) < 1e-5
    assert eng.hf.config._attn_implementation == "sdpa"  # switched back


def test_src_equals_dst_changes_nothing(eng):
    r = hpp(eng, src="b_FT", dst="b_FT", heads=HEADS, pos="all", together=True, parts=["pattern", "value", "query", "key", "output", "pattern+value"])
    assert all(abs(v) < TOL for v in r["joint"]["delta"].values())
    assert r["joint"]["recovery"]["output"] is None  # m_src == m_dst: recovery undefined, not nan


@pytest.mark.parametrize("pos", ["decision", "obs", "all"])
def test_pattern_plus_value_equals_output_equals_head_sweep(eng, pos):
    r = hpp(eng, src="b_TT", dst="b_FT", heads=HEADS, pos=pos, parts=["pattern+value", "query+key", "pattern", "output"])
    hs = sweep(eng, src="b_TT", dst="b_FT", heads=HEADS, pos=pos)
    ref = {(l, h): v for l, h, v in hs["per_head"]}
    for row in r["per_head"]:
        l, h = row["head"]
        d = row["delta"]
        assert abs(d["pattern+value"] - d["output"]) < TOL
        assert abs(d["query+key"] - d["pattern"]) < TOL  # src query x src key == src pattern at the query rows
        assert abs(row["recovery"]["output"] - ref[(l, h)]) < 5e-3  # head_sweep rounds to 3 decimals
    assert max(abs(row["delta"]["output"]) for row in r["per_head"]) > 1e-5  # not a vacuous test
    j = hpp(eng, src="b_TT", dst="b_FT", heads=HEADS, pos=pos, together=True, parts=["pattern+value", "output"])["joint"]
    jh = sweep(eng, src="b_TT", dst="b_FT", heads=HEADS, pos=pos, together=True)
    assert abs(j["delta"]["pattern+value"] - j["delta"]["output"]) < TOL
    assert abs(j["recovery"]["output"] - jh["recovery"]) < 1e-3 * max(1, abs(jh["recovery"]))


def test_parts_are_distinct_and_interaction_defined(eng):
    r = hpp(eng, src="b_TT", dst="b_FT", heads=[[3, 2]], pos="decision")["per_head"][0]
    vals = [r["delta"][p] for p in ("pattern", "value", "query", "key")]
    assert len({round(v, 7) for v in vals}) == 4
    rec = r["recovery"]
    assert abs(r["interaction"] - (rec["output"] - rec["pattern"] - rec["value"])) < 1e-9


def _head_outputs(eng, name, layer, edits=None):
    """Head outputs [T, H, hd] of `layer` for a context under the custom attention, with optional PP edits."""
    with eng._pp_mode():
        op._PP["edits"] = edits
        _, got = eng._forward([eng.ctx[name]["ids"]], [[]], capture={"head": [layer]}, lp_pos=[[]])
    return got["head"][layer][0]


def test_value_and_key_patch_by_hand_and_gqa_isolation(eng):
    """Layer 0: value-patched head output at pos == dst pattern @ src V (hand-computed from the weights); the other
    query head in the same KV group, and all non-pos rows, are untouched."""
    l, h = 0, 1  # kv head 0 is shared with query head 0
    g = eng.H // eng.hf.config.num_key_value_heads
    kv = h // g
    cd, cs = eng.ctx["b_FT"], eng.ctx["b_TT"]
    T = len(cd["ids"])
    pos = [T - 1, T - 5]
    dp = torch.tensor(pos)
    with torch.inference_mode():
        att, lay = eng.layers[l].self_attn, eng.layers[l]

        def v_of(ids):
            x = lay.input_layernorm(eng.hf.model.embed_tokens(torch.tensor([ids])))
            return att.v_proj(x).view(1, T, -1, eng.hd)[0, :, kv]  # [T, hd]
        Vs, Vd = v_of(cs["ids"]), v_of(cd["ids"])
        clean = _head_outputs(eng, "b_FT", l)

        def cap(name):
            with eng._pp_mode():
                op._PP["capture"] = {l: None}
                eng._forward([eng.ctx[name]["ids"]], [[]], lp_pos=[[]])
                return op._PP["capture"][l]
        sr, sd = cap("b_TT"), cap("b_FT")
        P = sd["p"]  # dst pattern [H, T, T], fp32
        assert torch.allclose(sr["v"][kv], Vs, atol=1e-5)
        mk = lambda parts, hh=h: {l: {"src": sr, "dpos": dp, "spos": dp, "kpos": torch.arange(T), "heads": [(hh, set(parts))]}}
        pv = _head_outputs(eng, "b_FT", l, mk(["value"]))
        assert torch.allclose(pv[pos, h], torch.einsum("pt,td->pd", P[h][pos], Vs), atol=1e-5)
        assert not torch.allclose(pv[pos, h], clean[pos, h], atol=1e-6)
        other = 0  # same KV head, not patched
        assert torch.equal(pv[:, other], clean[:, other])
        keep = [i for i in range(T) if i not in pos]
        assert torch.equal(pv[keep, h], clean[keep, h])
        pp = _head_outputs(eng, "b_FT", l, mk(["pattern"]))  # src pattern rows @ dst V
        assert torch.allclose(pp[pos, h], torch.einsum("pt,td->pd", sr["p"][h][pos], Vd), atol=1e-5)
        assert torch.equal(pp[:, other], clean[:, other]) and torch.equal(pp[keep, h], clean[keep, h])
        # key patch: pattern recomputed from dst query and src keys, hand-computed with the model's own norm/rope
        pk = _head_outputs(eng, "b_FT", l, mk(["key"]))
        assert not torch.allclose(pk[pos, h], clean[pos, h], atol=1e-6)
        assert torch.equal(pk[:, other], clean[:, other]) and torch.equal(pk[keep, h], clean[keep, h])
        # query patched with src's own query, key left at dst: differs from the clean dst; full q+k+v+... == src output
        full = _head_outputs(eng, "b_FT", l, mk(["output"]))
        assert torch.allclose(full[pos, h], sr["z"][pos, h], atol=1e-6)
        qk_v = _head_outputs(eng, "b_FT", l, mk(["query", "key", "value"]))
        assert torch.allclose(qk_v[pos, h], sr["z"][pos, h], atol=1e-5)  # all three from src == src's head output


def test_length_mismatch_and_bad_args(eng):
    from interpctl.engine import LabError

    eng.call("ctx_add", {"name": "pp_short", "text": "The cat sat.", "metric": {"suffix": " The cat", "a": " sat", "b": " ran"}})
    eng.call("ctx_add", {"name": "pp_long", "text": "The cat sat on the mat.", "metric": {"suffix": " The cat", "a": " sat", "b": " ran"}})
    with pytest.raises(LabError, match="parts must be"):
        hpp(eng, src="b_TT", dst="b_FT", heads=[[1, 0]], parts=["nope"])
    with pytest.raises(LabError, match="out of range"):
        hpp(eng, src="b_TT", dst="b_FT", heads=[[99, 0]])
    with pytest.raises(LabError, match="align must be"):
        hpp(eng, src="b_TT", dst="b_FT", heads=[[1, 0]], align="x")
    with pytest.raises(LabError, match="equal length"):
        hpp(eng, src="pp_short", dst="pp_long", heads=[[1, 0]], parts=["pattern"], align="position")
    for part in ("query", "query+key", "key", "value", "pattern", "output"):  # cross-length now goes through the key map
        r = hpp(eng, src="pp_short", dst="pp_long", heads=[[1, 0]], parts=[part])
        assert set(r["per_head"][0]["recovery"]) == {part} and r["pos"] == [len(eng.ctx["pp_long"]["ids"]) - 1]
        assert r["map"]["align"] == "map" and r["map"]["n_pairs"] >= 4
    assert eng.hf.config._attn_implementation == "sdpa"


def test_via_call_and_journal(eng):
    r = eng.call("head_part_patch", {"src": "b_TT", "dst": "b_FT", "heads": [[3, 2]], "parts": ["pattern", "value"]})
    assert set(r["per_head"][0]["recovery"]) == {"pattern", "value"} and "interaction" in r["per_head"][0]


def test_kpos_restricts_key_and_value(eng):
    kw = dict(src="b_TT", dst="b_FT", heads=[[3, 2], [2, 1]], parts=["value", "key", "output"])
    full = hpp(eng, **kw)["per_head"]
    allp = hpp(eng, kpos="all", **kw)["per_head"]
    none = hpp(eng, kpos=[], **kw)["per_head"]
    obs = hpp(eng, kpos="obs", **kw)["per_head"]
    for f, a, n, o in zip(full, allp, none, obs):
        assert all(abs(f["delta"][p] - a["delta"][p]) < 1e-9 for p in f["delta"])
        assert abs(n["delta"]["value"]) < TOL and abs(n["delta"]["key"]) < TOL
        assert abs(o["delta"]["output"] - f["delta"]["output"]) < 1e-9  # kpos does not touch 'output'
    assert any(abs(o["delta"]["value"] - f["delta"]["value"]) > 1e-6 for o, f in zip(obs, full))


def test_docstring_states_measured_noise_and_cost():
    doc = op.PatternOps.op_head_part_patch.__doc__
    assert "~1e-2" not in doc and "0.2 s" not in doc
    assert "~0.5 logit" in doc and "~0.25" in doc and "~2 s" in doc and "ALWAYS evaluated" in doc
    assert "RE-ROTATED" in doc and "unmapped" in doc and "max_unmapped" in doc and "END-aligned" in doc


# ----------------------------------------------------------------------------- equal-length path is unchanged
# golden values: first recorded from the pre-feature implementation on the old built-in example contexts (same mock weights, fp32
# CPU; they matched to a few ulps across platforms), re-recorded on 2026-11-23 when the fixture became tests/_ctx.two_by_two
# (same op code, new contexts). They pin the equal-length path against later changes to head_part_patch.
ULP = 2.0 ** -20  # fp32 spacing for |x| in [8, 16)
GOLDEN_DECISION = {  # (layer, head): (pattern, value, query, key, output, interaction)
    (1, 0): (0.0005931854248046875, -0.00308990478515625, 0.0006971359252929688, -0.00015163421630859375, -0.0020532608032226562, -0.12015503875969002),
    (2, 1): (-0.0014019012451171875, 0.0016565322875976562, -0.00055694580078125, -0.0008745193481445312, 6.580352783203125e-05, 0.051162790697674376),
    (3, 2): (-0.00015544891357421875, -0.0011692047119140625, 0.00023365020751953125, -0.00039005279541015625, -0.0010318756103515625, -0.07932816537467702),
}


def test_equal_length_path_unchanged(eng):
    r = hpp(eng, src="b_TT", dst="b_FT", heads=[[1, 0], [2, 1], [3, 2]], pos="decision")
    assert r["align"] == "position" and "map" not in r
    for row in r["per_head"]:
        g = GOLDEN_DECISION[tuple(row["head"])]
        got = [row["delta"][p] for p in ("pattern", "value", "query", "key", "output")]
        # mock log-probs are ~ -11.9, where one fp32 ulp is 2**-20; reassociation (batch shape, CPU arch) moves the deltas by
        # a few ulps, and the interaction (a ratio over the ~3.7e-3 readout gap; 1.1e-3 kept as a looser bound) by a few ulps / gap
        assert got == pytest.approx(g[:5], abs=5 * ULP, rel=0)
        assert row["interaction"] == pytest.approx(g[5], abs=5 * ULP / 1.1e-3, rel=0)
        assert "unmapped" not in row


# ----------------------------------------------------------------------------- the key map
def _ctx_with_prefix(eng, base, name, n, tok=" and"):
    """Copy of context `base` with n neutral tokens inserted at the very start; spans shifted."""
    c = eng.ctx[base]
    pad = eng._enc(tok * n)
    assert len(pad) == n
    eng.ctx[name] = {**c, "name": name, "ids": pad + c["ids"], "spans": {k: [a + n, b + n] for k, (a, b) in c["spans"].items()}}
    eng._drop_cache(name)
    return pad


def test_key_map_identity_shift_and_orders(eng):
    km = op.key_map(eng.ctx["b_FT"], eng.ctx["b_FT"])
    assert km["s2d"] == list(range(len(eng.ctx["b_FT"]["ids"]))) and km["stats"]["n_token_mismatch"] == 0
    _ctx_with_prefix(eng, "b_FT", "pp_pad_FT", 7)
    km = op.key_map(eng.ctx["b_FT"], eng.ctx["pp_pad_FT"])
    assert km["s2d"] == [i + 7 for i in range(len(eng.ctx["b_FT"]["ids"]))]
    assert km["stats"]["n_src_unmapped"] == 0 and km["stats"]["n_dst_unmapped"] == 7 and km["stats"]["n_token_mismatch"] == 0
    # across orders (self_then_obs -> obs_then_self): the OBS span moves, wording (and length) differs
    two_by_two(eng, "ob", order="obs_then_self")
    two_by_two(eng, "so", order="self_then_obs")
    cs, cd = eng.ctx["so_TT"], eng.ctx["ob_FT"]
    km = op.key_map(cs, cd)
    s2d, d2s = km["s2d"], km["d2s"]
    assert all(d2s[s2d[i]] == i for i in range(len(s2d)) if s2d[i] >= 0)  # one-to-one
    (os_, oe), (od, oe_d) = cs["spans"]["obs"], cd["spans"]["obs"]
    n = min(oe - os_, oe_d - od)
    assert [s2d[oe - 1 - i] for i in range(n)] == [oe_d - 1 - i for i in range(n)]  # end-aligned obs
    ss, se = cs["spans"]["self"]
    ds, de = cd["spans"]["self"]
    if se - ss == de - ds:
        assert [s2d[ss + i] for i in range(se - ss)] == [ds + i for i in range(de - ds)]
    assert s2d[len(s2d) - 1] == len(d2s) - 1  # decision / question end
    qs, qe = cs["spans"]["question"]
    assert [s2d[i] for i in range(qs, qe)] == list(range(cd["spans"]["question"][0], cd["spans"]["question"][1]))
    assert km["stats"]["n_pairs"] > 0.9 * min(len(s2d), len(d2s)) and km["stats"]["span_align"]["obs"] in ("index", "end")
    assert km["stats"]["linked_by"]["span"] > 0 and km["stats"]["linked_by"]["diff"] > 0


# ----------------------------------------------------------------------------- planted exact cross-length recovery
@pytest.fixture
def hidden_prefix(eng):
    """pp_pad_<cell> = context with 7 neutral tokens inserted at the START whose keys are masked out of every query
    row of every layer (the inserted rows attend only to themselves): the model then computes exactly what it computes
    without them, because RoPE depends on relative positions only and all real tokens shift by the same amount. So a
    cross-length patch into the padded dst must equal the equal-length patch into the plain dst, IF patched keys and
    queries are re-rotated to the dst positions (they are, in key_map mode)."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    n = 7
    for cell in ("FT", "TT", "TF"):
        _ctx_with_prefix(eng, f"b_{cell}", f"pp_pad_{cell}", n)
    Tp = len(eng.ctx["pp_pad_FT"]["ids"])
    st = {"on": True}

    def hidden(module, q, k, v, mask, scaling, dropout=0.0, **kw):
        T = q.shape[2]
        if st["on"] and T >= Tp:
            i = torch.arange(T)
            allow = (i[None] <= i[:, None]) & (i[None] >= n)
            allow[:n] = False
            allow[torch.arange(n), torch.arange(n)] = True
            mask = torch.zeros(1, 1, T, T).masked_fill(~allow, float("-inf")).to(q.dtype)
        return op._pp_attention(module, q, k, v, mask, scaling, dropout, **kw)

    ALL_ATTENTION_FUNCTIONS.register(op.IMPL, hidden)
    try:
        yield n, st
    finally:
        ALL_ATTENTION_FUNCTIONS.register(op.IMPL, op._pp_attention)


@pytest.mark.parametrize("pos,kpos", [("decision", None), ("obs", None), ("decision", "obs"), ("after:self", None)])
def test_cross_length_recovers_equal_length_every_part(eng, hidden_prefix, pos, kpos):
    n, _ = hidden_prefix
    PA = ["pattern", "value", "query", "key", "output", "pattern+value", "query+key"]
    kw = dict(src="b_TT", heads=HEADS, parts=PA, kpos=kpos)
    ref = hpp(eng, dst="b_FT", pos=pos, **kw)
    r = hpp(eng, dst="pp_pad_FT", pos=pos, **kw)
    assert r["map"]["align"] == "map" and r["map"]["n_dst_unmapped"] == n and r["map"]["n_src_unmapped"] == 0
    assert r["pos"] == [p + n for p in ref["pos"]] and r["map"]["pos_src"] == ref["pos"]
    assert abs(r["m_dst"] - ref["m_dst"]) < 2e-5 and abs(r["m_src"] - ref["m_src"]) < 1e-9
    big = 0.0
    for a, b in zip(ref["per_head"], r["per_head"]):
        for p in PA:
            assert abs(a["delta"][p] - b["delta"][p]) < 2e-5, (a["head"], p, a["delta"][p], b["delta"][p])
            big = max(big, abs(a["delta"][p]))
        assert b["unmapped"]["mass_mean"] < 1e-6 and b["unmapped"]["n_keys"] == 0  # every src key is mapped
    assert big > 5e-5  # not vacuous (mock-model metric deltas are ~1e-4, quantised at ~2e-7)
    # the inserted tokens do matter when unmasked: without the mask the dst metric differs (so the masking is what makes it exact)
    hidden_prefix[1]["on"] = False
    assert abs(hpp(eng, dst="pp_pad_FT", pos="decision", **kw)["m_dst"] - ref["m_dst"]) > 1e-4
    hidden_prefix[1]["on"] = True


def test_cross_length_head_outputs_exact_and_rope_matters(eng, hidden_prefix):
    """Head output rows of the patched layer, not just the metric: key / query / value / pattern patches into the
    padded dst match the equal-length patch (atol 1e-5 on O(0.1) activations); without re-rotation they do not."""
    n, _ = hidden_prefix
    l, h = 2, 1
    T = len(eng.ctx["b_FT"]["ids"])
    pos = [T - 1, T - 3, T - 12]

    def run(src, dst, part, rerot=None):
        with eng._pp_mode():
            _PP = op._PP
            _PP["capture"] = {l: None}
            eng._forward([eng.ctx[src]["ids"]], [[]], lp_pos=[[]])
            cap = _PP["capture"][l]
            _PP["capture"] = None
            cd, cs = eng.ctx[dst], eng.ctx[src]
            sh = len(cd["ids"]) - len(cs["ids"])
            dp, sp = torch.tensor([p + sh for p in pos]), torch.tensor(pos)
            ed = {"src": cap, "dpos": dp, "spos": sp, "kpos": torch.arange(sh, sh + T), "heads": [(h, {part})]}
            if sh:
                dm = torch.arange(T) + sh
                rr = rerot or eng._rerot
                ed.update(dmap=dm, kd=torch.arange(sh, sh + T), ks=torch.arange(T), q_new=rr(cap["q"][:, sp], dp - sp),
                          k_new=rr(cap["k"], torch.full((T,), sh)))
            _PP["edits"] = {l: ed}
            _, got = eng._forward([cd["ids"]], [[]], capture={"head": [l]}, lp_pos=[[]])
            _PP["edits"] = None
        return got["head"][l][0][sh:][pos, h]

    with torch.inference_mode():
        for part in ("key", "query", "value", "pattern", "output"):
            a, b = run("b_TT", "b_FT", part), run("b_TT", "pp_pad_FT", part)
            assert torch.allclose(a, b, atol=1e-5), (part, (a - b).abs().max())
        bad = run("b_TT", "pp_pad_FT", "key", rerot=lambda x, d: x)  # src phase kept: wrong relative positions
        assert not torch.allclose(run("b_TT", "b_FT", "key"), bad, atol=1e-4)
        badq = run("b_TT", "pp_pad_FT", "query", rerot=lambda x, d: x)
        assert not torch.allclose(run("b_TT", "b_FT", "query"), badq, atol=1e-4)


def test_rerot_composes_and_inverts(eng):
    x = torch.randn(3, 5, eng.hd)
    d = torch.tensor([0, 3, -2, 7, 1])
    assert torch.equal(eng._rerot(x, torch.zeros(5, dtype=torch.long)), x)
    y = eng._rerot(eng._rerot(x, d), -d)
    assert torch.allclose(x, y, atol=1e-5)
    assert torch.equal(eng._rerot(x, d)[:, 0], x[:, 0])  # delta 0 rows untouched bit-exactly
    assert torch.allclose(eng._rerot(eng._rerot(x, d), d), eng._rerot(x, 2 * d), atol=1e-5)  # additive


# ----------------------------------------------------------------------------- unmapped mass is reported and handled
def test_unmapped_mass_reported_dropped_and_renormalised(eng):
    from interpctl.engine import LabError

    n = 7
    _ctx_with_prefix(eng, "b_TT", "pp_open_TT", n)  # src = padded, NOT masked: its pad keys get real attention mass
    heads = [[1, 0], [3, 2]]
    r = hpp(eng, src="pp_open_TT", dst="b_FT", heads=heads, parts=["value", "output"])
    assert r["map"]["n_src_unmapped"] == n and r["map"]["n_dst_unmapped"] == 0
    with torch.inference_mode(), eng._pp_mode():
        op._PP["capture"] = {l: None for l, _ in heads}
        eng._forward([eng.ctx["pp_open_TT"]["ids"]], [[]], lp_pos=[[]])
        cap, op._PP["capture"] = op._PP["capture"], None
    for row in r["per_head"]:
        l, h = row["head"]
        want = float(cap[l]["p"][h, -1, :n].sum())  # independent: src attention mass at the decision row on the pad keys
        u = row["unmapped"]
        assert want > 1e-3 and u["mass_mean"] == pytest.approx(want, abs=1e-6) and u["mass_max"] == pytest.approx(want, abs=1e-6)
        assert u["n_keys"] == n and 0 <= u["n_keys_attended_1pct"] <= n
    # pattern part with a hand-computed renormalised pattern (layer 0, GQA head 1): src pattern minus pad keys, rescaled, @ dst V
    l, h = 0, 1
    T = len(eng.ctx["b_FT"]["ids"])
    g = eng.H // eng.hf.config.num_key_value_heads
    with torch.inference_mode():
        def cap0(name):
            with eng._pp_mode():
                op._PP["capture"] = {l: None}
                eng._forward([eng.ctx[name]["ids"]], [[]], lp_pos=[[]])
                c, op._PP["capture"] = op._PP["capture"][l], None
            return c
        sr, sd = cap0("pp_open_TT"), cap0("b_FT")
        dp = torch.tensor([T - 1])
        km = op.key_map(eng.ctx["pp_open_TT"], eng.ctx["b_FT"])
        dm = torch.tensor(km["s2d"])
        base = {"src": sr, "dpos": dp, "spos": dp + n, "kpos": torch.arange(T), "dmap": dm, "kd": torch.arange(T),
                "ks": torch.arange(T) + n, "q_new": eng._rerot(sr["q"][:, dp + n], dp - (dp + n)),
                "k_new": eng._rerot(sr["k"][:, n:], torch.full((T,), -n)), "heads": [(h, {"pattern"})]}
        got = _head_outputs(eng, "b_FT", l, {l: base})[T - 1, h]
        P = sr["p"][h, -1, n:]
        want = torch.einsum("t,td->d", P / P.sum(), sd["v"][h // g])
        assert torch.allclose(got, want, atol=1e-5) and abs(float(P.sum()) - 1) > 1e-3  # renormalisation really happened
    # rejection above the threshold only when the pattern part is requested
    th = max(row["unmapped"]["mass_mean"] for row in r["per_head"]) / 2
    with pytest.raises(LabError, match="max_unmapped"):
        hpp(eng, src="pp_open_TT", dst="b_FT", heads=heads, parts=["pattern"], max_unmapped=th)
    ok = hpp(eng, src="pp_open_TT", dst="b_FT", heads=heads, parts=["value"], max_unmapped=th)
    assert "note" in ok and all("interaction" not in row for row in ok["per_head"])
    ok = hpp(eng, src="pp_open_TT", dst="b_FT", heads=heads, parts=["pattern"], max_unmapped=1.0)
    assert all(row["unmapped"]["mass_mean"] > 0 for row in ok["per_head"]) and "interaction" in ok["per_head"][0]


def test_forced_map_on_equal_length_matches_position_mode(eng):
    kw = dict(src="b_TT", dst="b_FT", heads=HEADS, parts=["pattern", "value", "query", "key", "output"])
    a, b = hpp(eng, **kw), hpp(eng, align="map", **kw)
    assert b["map"]["n_pairs"] == len(eng.ctx["b_FT"]["ids"]) and b["map"]["n_src_unmapped"] == 0
    for x, y in zip(a["per_head"], b["per_head"]):
        assert all(abs(x["delta"][p] - y["delta"][p]) < TOL for p in x["delta"])
        assert abs(x["interaction"] - y["interaction"]) < 1e-2  # recoveries divide tiny deltas by tiny m_src - m_dst


def test_cross_order_runs_and_reports(eng):
    """so_TT (self_then_obs) -> ob_FT (obs_then_self) and back; lengths differ here, mapping reported, parts finite."""
    for s_, d_ in (("so_TT", "ob_FT"), ("ob_FT", "so_TT")):
        r = hpp(eng, src=s_, dst=d_, heads=HEADS, max_unmapped=1.0)
        assert r["map"]["align"] == "map" and r["map"]["n_pairs"] > 0 and r["map"]["span_align"]["obs"] in ("index", "end")
        for row in r["per_head"]:
            assert set(row["recovery"]) == set(op.PARTS) and set(row["unmapped"]) >= {"mass_mean", "mass_max", "n_keys", "n_keys_attended_1pct"}
        k = hpp(eng, src=s_, dst=d_, heads=[[3, 2]], parts=["value"], kpos="obs", align="map")
        assert "kpos_unmapped" in k["map"]
