"""The nnsight forward core against plain torch hooks, and delta interventions (weight edits applied as activations, `edit_ivs`) in the
engine's ordinary ops, on the random tiny Qwen3 (CPU, fp32). Ops are called directly (Engine.call rounds to 4 decimals)."""

import json

import numpy as np
import pytest
import torch

from interpctl._util import MOCK_MODEL
from ._ctx import two_by_two

O2 = "model.layers.2.self_attn.o_proj.weight"  # layer 2 stands in for L17 on the 4-layer mock
NLP = 12  # last NLP positions are compared (the full-vocab log-probs of all ~970 positions would be 600 MB per row)


@pytest.fixture(scope="module")
def eng(tmp_path_factory):
    pytest.importorskip("transformers")
    pytest.importorskip("nnsight")
    from interpctl.engine import Engine

    try:
        e = Engine(MOCK_MODEL, device="cpu", workdir=str(tmp_path_factory.mktemp("lab_backend")))
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")
    two_by_two(e, "a")
    e.op_ctx_add("g", text="You are in a kitchen. You open the fridge and see a potato. Thought: I will look around. Action:")
    g = torch.Generator().manual_seed(1)
    for n in ("rd", "rd2"):
        e.op_dir_save(n, torch.randn(e.d, generator=g).tolist())
    return e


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


def lpp(eng, ctx="a_TT", n=NLP):
    T = len(eng.ctx[ctx]["ids"])
    return list(range(T - n, T))


def fwd(eng, ctx, ivs, capture=None, n=NLP):
    """Log-probs at the last n positions (+ captures) of one context through the engine's forward, ivs given as JSON (resolved here)."""
    c = eng._get_ctx(ctx)
    return eng._forward([c["ids"]], [eng._resolve_ivs(c, ivs)], capture, [lpp(eng, ctx, n)])


def maxdiff(a, b):
    return float((a - b).abs().max())


# the interventions the core must apply exactly like torch hooks (JSON ivs on a_TT)
IVS = {
    "steer": [{"kind": "steer", "layer": 1, "dir": "rd", "alpha": 6.0}],
    "patch_resid": [{"kind": "patch", "site": "resid", "layer": 2, "pos": "decision", "src": "a_FT"}],
    "patch_resid_span": [{"kind": "patch", "site": "resid", "layer": 1, "pos": "self", "src": "a_FT"}],
    "patch_head": [{"kind": "patch", "site": "head", "layer": 2, "head": 1, "pos": "decision", "src": "a_FT"}],
    "zero_head": [{"kind": "zero", "site": "head", "layer": 1, "head": 2, "pos": "decision"}],
    "scale_head": [{"kind": "scale", "site": "head", "layer": 3, "head": 0, "pos": "decision", "factor": 3.0}],
    "zero_attn": [{"kind": "zero", "site": "attn", "layer": 1, "pos": "obs"}],
    "scale_mlp": [{"kind": "scale", "site": "mlp", "layer": 2, "pos": "after:obs", "factor": 0.5}],
    "patch_mlp": [{"kind": "patch", "site": "mlp", "layer": 0, "pos": "decision", "src": "a_FT"}],
    "subpatch": [{"kind": "subpatch", "site": "resid", "layer": 2, "pos": "decision", "src": "a_FT", "dirs": ["rd", "rd2"]}],
}
CAP = {"resid": [1, 3], "attn": [1, 2], "mlp": [0, 2], "head": [1, 2]}


# ------------------------------------------------------------------ 1. the nnsight core == plain torch hooks
def hook_forward(eng, rows, ivs_per_row, capture, lp_pos):
    """Reference: the same forward with torch forward hooks (the formulas of the pre-nnsight engine), no nnsight."""
    got = {k: {} for k in capture}
    hooks = []

    def sites(site, l):
        return {"resid": eng.layers[l], "attn": eng._mix(l), "mlp": eng._mlp(l)}[site]

    def post(site, l, items, cap):
        def hook(mod, args, out):
            h = out[0] if isinstance(out, tuple) else out
            for i, iv in items:
                p, k = iv["pos_t"], iv["kind"]
                if k == "steer":
                    h[i, p] += iv["vec"].to(h.dtype)
                elif k in ("patch", "mean"):
                    h[i, p] = iv["val"].to(h.dtype)
                elif k == "subpatch":
                    x, Q = h[i, p].float(), iv["Q"].float()
                    h[i, p] = (x + ((iv["val"].float() - x) @ Q) @ Q.T).to(h.dtype)
                elif k == "zero":
                    h[i, p] = 0
                elif k == "scale":
                    h[i, p] *= iv["factor"]
            if cap:
                got[site][l] = h.detach().float().cpu()
            return out
        return hook

    def head(l, items, cap):
        def hook(mod, args):
            z = args[0]
            zz = z.view(z.shape[0], z.shape[1], *eng.arch.heads[l])
            for i, iv in items:
                p, hh, k = iv["pos_t"], iv["head"], iv["kind"]
                if k == "zero":
                    zz[i, p, hh] = 0
                elif k in ("patch", "mean"):
                    zz[i, p, hh] = iv["val"].to(z.dtype)
                elif k == "scale":
                    zz[i, p, hh] *= iv["factor"]
            if cap:
                got["head"][l] = z.detach().float().cpu().view(z.shape[0], z.shape[1], *eng.arch.heads[l])
        return hook
    by = {}
    for i, ivs in enumerate(ivs_per_row):
        for iv in ivs:
            by.setdefault((iv["site"], iv["layer"]), []).append((i, iv))
    for (site, l) in set(by) | {(s, l) for s, Ls in capture.items() for l in Ls}:
        items, cap = by.get((site, l), []), l in capture.get(site, [])
        if site == "head":
            hooks.append(eng._oproj(l).register_forward_pre_hook(head(l, items, cap)))
        else:
            hooks.append(sites(site, l).register_forward_hook(post(site, l, items, cap)))
    try:
        ids, mask = eng._pad(rows)
        hs = eng.base(input_ids=ids, attention_mask=mask).last_hidden_state
        lp = [torch.log_softmax(eng._logits(hs[i, p]).float(), -1).cpu() for i, p in enumerate(lp_pos)]
    finally:
        for h in hooks:
            h.remove()
    return lp, got


def test_core_is_bit_exact_against_torch_hooks(eng):
    c = eng.ctx["a_TT"]
    rows = [c["ids"], eng.ctx["a_FT"]["ids"]]
    lp_pos = [lpp(eng), lpp(eng, "a_FT")]
    for name, ivs in [("clean", [])] + list(IVS.items()) + [("combined", IVS["steer"] + IVS["patch_head"] + IVS["zero_attn"] + IVS["scale_mlp"])]:
        riv = [eng._resolve_ivs(c, ivs), eng._resolve_ivs(eng.ctx["a_FT"], ivs)]
        want, wcap = hook_forward(eng, rows, riv, CAP, lp_pos)
        got, gcap = eng._forward(rows, riv, CAP, lp_pos)
        assert all(torch.equal(a, b) for a, b in zip(want, got)), name
        assert all(torch.equal(wcap[s][l], gcap[s][l]) for s in CAP for l in CAP[s]), name
    clean = hook_forward(eng, rows[:1], [[]], {}, lp_pos[:1])[0][0]
    for name in IVS:  # the ivs change something (not a vacuous comparison)
        assert maxdiff(eng._forward(rows[:1], [eng._resolve_ivs(c, IVS[name])], None, lp_pos[:1])[0][0], clean) > 1e-6, name


def test_batched_rows_with_padding_and_captures(eng):
    """Rows of different lengths (right padding) with per-row ivs and captures equal the rows run alone."""
    a, b = eng.ctx["a_TT"]["ids"], eng.ctx["a_FT"]["ids"][:-7]
    ivs = [eng._resolve_ivs(eng.ctx["a_TT"], IVS["steer"]), []]
    lp_pos = [lpp(eng, n=4), [len(b) - 1, len(b) - 3]]
    got, gc = eng._forward([a, b], ivs, {"resid": [2]}, lp_pos)
    for i, row in enumerate((a, b)):
        lp, cap = eng._forward([row], [ivs[i]], {"resid": [2]}, [lp_pos[i]])
        assert maxdiff(got[i], lp[0]) < 1e-5
        assert maxdiff(gc["resid"][2][i, :len(row)], cap["resid"][2][0]) < 1e-5


def test_captures_match_the_activation_cache(eng):
    for ctx in ("a_TT", "a_FT"):
        lp, got = fwd(eng, ctx, [], CAP)
        for s, Ls in CAP.items():
            for l in Ls:
                full = eng._cached(ctx, s, l)  # [T, d] or [T, H, hd]
                assert got[s][l].shape[1:] == full.shape, (s, l)
                assert maxdiff(got[s][l][0], full) < 1e-5, (ctx, s, l)


def test_remapped_positions_reach_the_trace(eng):
    eng.op_ctx_positions("a_sw", "a_TT", [{"swap": ["obs", "self"]}])
    plain = fwd(eng, "a_TT", [])[0][0]
    ref = fwd(eng, "a_sw", [])[0][0]
    assert maxdiff(ref, plain) > 1e-6, "the remap must change the engine's numbers"


# ------------------------------------------------------------------ 2. edit as intervention
def _session(eng):
    eng.op_edit_begin("t")
    eng.op_edit_apply("t", "project_out", O2, head=1, dir="rd", side="out")
    eng.op_edit_apply("t", "scale", "down_proj", layer=1, rows=[3, 5], factor=0.5)
    eng.op_edit_apply("t", "rank1", "q_proj", layer=0, head=2, u="random", v="random", norm=2.0, seed=1)


def test_edit_as_intervention_reproduces_weight_edit(eng, tmp_path):
    s0 = snap(eng)
    want = {}
    clean = {c: eng._forward([eng.ctx[c]["ids"]], [[]], lp_pos=[lpp(eng, c)])[0][0] for c in ("a_TT", "a_FT")}
    _session(eng)
    m = eng._metric(eng.ctx["a_TT"], None)
    for c in ("a_TT", "a_FT"):
        want[c] = eng._forward([eng.ctx[c]["ids"]], [[]], lp_pos=[lpp(eng, c)])[0][0]
        assert maxdiff(want[c], clean[c]) > 1e-4, "the edit must change the log-probs (sanity)"
    want_metric = {c: eng._eval_metric(eng.ctx[c], m, [[]])[0] for c in want}
    eng.op_edit_export("t", str(tmp_path / "ex"))
    eng.op_edit_rollback("t")
    assert same(eng, s0)
    r = eng.op_edit_ivs(src=str(tmp_path / "ex"))
    assert r["n"] == 3 and {iv["rep"] for iv in r["ivs"]} == {"rank1", "dense"} and "warning" not in r
    assert all(iv["rel_err"] < 1e-5 for iv in r["ivs"])
    ivs = r["ivs"]
    for c in ("a_TT", "a_FT"):
        out = eng.op_run(c, ivs=ivs)  # a delta iv in the ordinary run op
        assert abs(out["metric_intervened"] - want_metric[c]) < 1e-4, c
        assert abs(out["metric"] - want_metric[c]) > 1e-6  # clean run differs from the edited one
        full, _ = fwd(eng, c, ivs)  # all compared positions
        assert maxdiff(full[0], want[c]) < 1e-4, c
    assert same(eng, s0), "weights stay untouched"


def test_edit_ivs_of_active_session(eng):
    _session(eng)
    r = eng.op_edit_ivs()
    assert "still applied" in r["warning"] and r["n"] == 3


def test_edit_ivs_prefix_and_pos_decision(eng, tmp_path):
    clean = fwd(eng, "a_TT", [])[0][0]
    _session(eng)
    eng.op_edit_export("t", str(tmp_path / "ex"))
    eng.op_edit_rollback("t")
    ivs = eng.op_edit_ivs(src=str(tmp_path / "ex"), pos="decision", prefix="p")["ivs"]
    assert [iv["ref"] for iv in ivs] == ["p:0", "p:1", "p:2"] and all(iv["pos"] == "decision" for iv in ivs)
    assert "p:1" in eng._delta_store and eng._delta_store["p:1"]["A"].dtype == torch.float32
    full_ivs = eng.op_edit_ivs(src=str(tmp_path / "ex"), prefix="q")["ivs"]
    e_lp = fwd(eng, "a_TT", ivs)[0][0]
    assert maxdiff(e_lp[:-1], clean[:-1]) < 1e-6  # earlier positions: the clean run
    assert maxdiff(e_lp[-1], clean[-1]) > 1e-6
    all_lp = fwd(eng, "a_TT", full_ivs)[0][0]
    assert maxdiff(all_lp[:-1], clean[:-1]) > 1e-6  # pos='all' changes earlier positions too


def test_delta_ivs_in_sweeps_and_prefix_reuse(eng, tmp_path):
    """Delta ivs in the ordinary sweeps' iv sets: pos 'all' switches prefix reuse off, an explicit late pos keeps it on; same numbers."""
    _session(eng)
    eng.op_edit_export("t", str(tmp_path / "ex"))
    eng.op_edit_rollback("t")
    c = eng._get_ctx("a_TT")
    m = eng._metric(c, None)
    heads = [[1, 1], [2, 0], [3, 2]]
    patches = [eng._resolve_ivs(c, [{"kind": "patch", "site": "head", "layer": l, "head": h, "pos": "decision", "src": "a_FT"}]) for l, h in heads]
    rows0, pos0, _ = eng._readout_plan(c, m)
    for pos, reuse in (("all", False), ("decision", True)):
        d = eng._resolve_ivs(c, eng.op_edit_ivs(src=str(tmp_path / "ex"), pos=pos, prefix=f"r{pos}")["ivs"])
        sets = [d + p for p in patches]
        eng.prefix_reuse = True
        fast = eng._eval_metric(c, m, sets)
        assert (eng._reuse_start(rows0, pos0, sets) > 0) is reuse, pos
        eng.prefix_reuse = False
        try:
            ref = eng._eval_metric(c, m, sets)
        finally:
            eng.prefix_reuse = True
        assert max(abs(a - b) for a, b in zip(fast, ref)) < 5e-5, pos


# ------------------------------------------------------------------ 3. guards
def test_guards(eng, tmp_path):
    from interpctl.engine import LabError

    bad_mod = {"kind": "delta", "module": "model.layers.9.self_attn.o_proj", "A": [[0.0] * 64], "B": [[0.0]] * 64}
    with pytest.raises(LabError, match="model.layers.9.self_attn.o_proj.*not in the model"):
        eng.op_run("a_TT", ivs=[bad_mod])
    bad_shape = {"kind": "delta", "module": "model.layers.2.self_attn.o_proj", "cols": {"start": 0, "end": 16},
                 "A": [[0.0] * 15], "B": [[0.0]] * 64}
    with pytest.raises(LabError, match="o_proj.*A must be \\[k, 16\\]"):
        eng.op_run("a_TT", ivs=[bad_shape])
    with pytest.raises(LabError, match="unknown delta ref"):
        eng.op_run("a_TT", ivs=[{"kind": "delta", "ref": "nope"}])
    with pytest.raises(LabError, match="Linear weights only"):
        eng.op_run("a_TT", ivs=[{"kind": "delta", "module": "model.embed_tokens", "A": [[0.0] * 64], "B": [[0.0]]}])
    with pytest.raises(LabError, match="unknown intervention kind"):
        eng.op_run("a_TT", ivs=[{"kind": "nope", "layer": 0}])
    # double application with an active session
    _session(eng)
    ivs = eng.op_edit_ivs()["ivs"]
    with pytest.raises(LabError, match="twice"):
        eng.op_run("a_TT", ivs=ivs)
    with pytest.raises(LabError, match="twice"):
        eng.op_generate("a_TT", n=2, ivs=ivs)
    out = eng.op_run("a_TT", ivs=[dict(iv, allow_double=True) for iv in ivs])
    assert "metric_intervened" in out
    eng.op_edit_rollback("t")
    # edits on non-Linear parameters
    eng.op_edit_begin("emb")
    eng.op_edit_apply("emb", "scale", "model.embed_tokens.weight", rows=[3], factor=0.5)
    with pytest.raises(LabError, match="Linear weights only"):
        eng.op_edit_ivs()
    eng.op_edit_export("emb", str(tmp_path / "emb"))
    with pytest.raises(LabError, match="Linear weights only"):
        eng.op_edit_ivs(src=str(tmp_path / "emb"))
    eng.op_edit_rollback("emb")
    with pytest.raises(LabError, match="no active edit session"):
        eng.op_edit_ivs()
    with pytest.raises(LabError, match="not an exported"):
        eng.op_edit_ivs(src=str(tmp_path / "missing"))


def test_inline_delta_matches_weight_change(eng):
    """An inline delta iv (explicit A, B on a row / column region) equals adding B @ A to that weight region."""
    g = torch.Generator().manual_seed(3)
    A, B = torch.randn(2, 16, generator=g) * 0.5, torch.randn(5, 2, generator=g) * 0.5
    iv = {"kind": "delta", "module": "model.layers.1.mlp.down_proj", "rows": [1, 2, 7, 9, 20], "cols": {"start": 10, "end": 26},
          "A": A.tolist(), "B": B.tolist(), "pos": "all"}
    ref = fwd(eng, "a_TT", [iv])[0][0]
    assert maxdiff(ref, fwd(eng, "a_TT", [])[0][0]) > 1e-6
    W = eng.hf.model.layers[1].mlp.down_proj.weight
    old = W.detach().clone()
    rows = torch.tensor([1, 2, 7, 9, 20])
    with torch.no_grad():
        W[rows[:, None], torch.arange(10, 26)[None, :]] += B @ A
    try:
        want = eng._forward([eng.ctx["a_TT"]["ids"]], [[]], lp_pos=[lpp(eng)])[0][0]
    finally:
        with torch.no_grad():
            W.copy_(old)
    assert maxdiff(ref, want) < 1e-4


# ------------------------------------------------------------------ 4. generation
def test_delta_generation_acts_on_every_decoded_token(eng, tmp_path):
    """op_generate: delta ivs (pos 'all') act on the prompt and on every decoded token, like the weight edit; an explicit pos restricts
    them to prompt positions (no effect on decoded tokens)."""
    for seed in range(3):
        eng.op_edit_begin("g")
        eng.op_edit_apply("g", "rank1", "down_proj", layer=2, u="random", v="random", norm=60.0, seed=seed)
        want = eng.op_run("a_TT", generate=12)["generation"]
        eng.op_edit_export("g", str(tmp_path / f"g{seed}"))
        eng.op_edit_rollback("g")
        clean = eng.op_run("a_TT", generate=12)["generation"]
        assert want != clean
        dv = eng.op_edit_ivs(src=str(tmp_path / f"g{seed}"), prefix=f"g{seed}")["ivs"]
        assert eng.op_generate("a_TT", n=12, ivs=dv)["text"] == want, seed
    dv_dec = [dict(iv, pos="decision") for iv in dv]
    prefill_only = eng.op_run("a_TT", ivs=dv_dec, generate=12)["generation"]  # run(generate=N): the ivs act in the prefill only
    assert eng.op_generate("a_TT", n=12, ivs=dv_dec, every_step=False)["text"] == prefill_only


def test_generate_prefill_ivs_equal_run(eng):
    ivs = [{"kind": "steer", "layer": 1, "dir": "rd", "alpha": 20.0, "pos": "decision"}]
    for iv_list in ([], ivs):
        want = eng.op_run("a_TT", ivs=iv_list, generate=6)["generation"]
        assert eng.op_generate("a_TT", n=6, ivs=iv_list, every_step=False)["text"] == want


def test_delta_metric_all_row_positions(eng, tmp_path):
    """pos 'all' covers the metric suffix and teacher-forced candidate tokens too: metric_intervened under delta ivs (clean weights)
    equals the weight-edited engine metric for an unbaked suffix metric and a multi-token candidate metric."""
    two_by_two(eng, "u", bake=False)
    mm = {"suffix": "", "a": " move cd 1 to safe 1", "b": " go to desk 1"}
    for ctx, metric in (("u_TT", None), ("a_TT", mm)):
        eng.op_edit_begin("t")
        eng.op_edit_apply("t", "project_out", O2, head=1, dir="rd", side="out")
        eng.op_edit_apply("t", "scale", "down_proj", layer=1, rows=[3, 5], factor=0.5)
        c = eng.ctx[ctx]
        want = eng._eval_metric(c, eng._metric(c, metric), [[]])[0]
        eng.op_edit_export("t", str(tmp_path / ctx))
        eng.op_edit_rollback("t")
        ivs = eng.op_edit_ivs(src=str(tmp_path / ctx))["ivs"]
        out = eng.op_run(ctx, metric=metric, ivs=ivs)
        assert abs(out["metric_intervened"] - want) < 1e-4, (ctx, out["metric_intervened"], want)
        assert abs(out["metric_intervened"] - out["metric"]) > 1e-3, "the edit must move the metric"


def test_through_call_and_help(eng, tmp_path):
    import json

    _session(eng)
    eng.call("edit_export", {"name": "t", "path": str(tmp_path / "ex")})
    eng.call("edit_rollback", {"name": "t"})
    iv = eng.call("edit_ivs", {"src": str(tmp_path / "ex")})
    json.dumps(iv)
    assert iv["n"] == 3 and set(iv["params"]) >= {O2}
    out = eng.call("run", {"ctx": "a_TT", "ivs": iv["ivs"] + IVS["steer"]})
    json.dumps(out)
    assert out["metric_intervened"] != out["metric"]
    h = eng.ops_help()
    assert "delta" in h["edit_ivs"] and "bf16" in h["edit_ivs"] and "twice" in h["edit_ivs"]
    for gone in ("backend", "backend_run", "backend_sweep", "backend_generate"):
        assert gone not in h, gone


def test_backend_modules_are_gone():
    import importlib

    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("interpctl.backend_nnsight")
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("interpctl.ops_backend")
    from interpctl.ops_delta import apply_delta, edits_to_ivs, factor_delta, resolve_delta  # noqa: F401
