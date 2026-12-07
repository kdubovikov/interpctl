"""Checks for the lenses: exact-Jacobian comparison, tuned-lens math, default
behaviour unchanged, controls, store metadata, error handling. MOCK_MODEL on CPU."""
import pytest
import torch

from interpctl._util import MOCK_MODEL


def _engine(tmp_path_factory, name, **kw):
    pytest.importorskip("transformers")
    from interpctl.engine import Engine

    try:
        return Engine(MOCK_MODEL, device="cpu", workdir=str(tmp_path_factory.mktemp(name)), **kw)
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")


@pytest.fixture(scope="module")
def eng(tmp_path_factory):
    e = _engine(tmp_path_factory, "lensrev")
    e.call("ctx_add", {"name": "c", "text": "The capital of France is"})
    e.call("ctx_add", {"name": "m", "text": "The capital of France is",
                       "metric": {"suffix": "", "a": " Paris", "b": " Rome"}})
    return e


def LabError():
    from interpctl.engine import LabError as E
    return E


def _manual_logit_lens(e, ctx, maps=None):
    """Independent logit-lens readout (top token per layer at the last position), optionally through maps[l] = [d, d(+1)]."""
    ids = list(e.ctx[ctx]["ids"])
    _, got = e._forward([ids], [[]], capture={"resid": list(range(e.L))})
    out = []
    for l in range(e.L):
        h = got["resid"][l][0, -1:]
        if maps is not None:
            T = maps[l]
            h = h @ T[:, : e.d].T + (T[:, e.d] if T.shape[1] > e.d else 0)
        lg = e._logits(e.hf.model.norm(h)).float()
        out.append([l, e.tok.decode([int(lg[0].argmax())])])
    return out


def _exact_mean_jacobian(e, rows, l):
    """mean over prompts and pairs t' >= t of d h_final^{t'} / d h_l^t, by d exact backward passes (unit probes)."""
    tot, pairs = torch.zeros(e.d, e.d), 0
    for r in rows:
        ids, st = torch.tensor([r]), {}

        def src(m, a, o):
            h = o[0] if isinstance(o, tuple) else o
            st["leaf"] = leaf = h.detach().clone().requires_grad_(True)
            return (leaf,) + tuple(o[1:]) if isinstance(o, tuple) else leaf

        def fin(m, a, o):
            st["fin"] = o[0] if isinstance(o, tuple) else o
        h1, h2 = e.layers[l].register_forward_hook(src), e.layers[e.L - 1].register_forward_hook(fin)
        with torch.inference_mode(False), torch.enable_grad():
            try:
                e.hf.model(input_ids=ids, attention_mask=torch.ones_like(ids))
            finally:
                h1.remove()
                h2.remove()
            for i in range(e.d):
                g, = torch.autograd.grad(st["fin"][0, :, i].sum(), st["leaf"], retain_graph=True)
                tot[i] += g[0].sum(0).float()
        pairs += len(r) * (len(r) + 1) // 2
    return tot / pairs


# ---------------------------------------------------------------- defaults unchanged
def test_default_lens_and_dir_vocab_unchanged(eng):
    base = eng.call("lens", {"ctx": "c"})
    assert base["per_layer"] == _manual_logit_lens(eng, "c")
    assert set(base) == {"per_layer", "cols", "positions"}
    assert eng.call("lens", {"ctx": "c", "kind": "logit"}) == base
    withm = eng.call("lens", {"ctx": "m", "topk": 3})
    assert "kind" not in withm and "control_logit" not in withm
    v = torch.randn(eng.d)
    eng.call("dir_save", {"name": "rv", "vector": v.tolist()})
    r = eng.call("dir_vocab", {"dir": "rv"})
    assert r == eng._vocab(v, 15) and set(r) == {"top", "bottom"}


# ---------------------------------------------------------------- jacobian
def test_jacobian_estimate_matches_exact_and_orientation(eng):
    r = eng.call("lens_fit", {"kind": "jacobian", "n_prompts": 2, "seed": 0})  # default: exact (all d probes)
    assert r["exact"] and "estimate" not in r
    assert r["n_samples"] == 2 * eng.d and r["n_probes"] == eng.d
    rows = eng._lens_rows(None, 2)
    assert r["n_pairs"] == sum(len(x) * (len(x) + 1) // 2 for x in rows)
    for l in (0, eng.L - 2):
        J = _exact_mean_jacobian(eng, rows, l)
        E = eng.lenses["jacobian"][l]
        err = float((E - J).norm() / J.norm())
        err_t = float((E - J.T).norm() / J.norm())
        assert err < 0.3, (l, err)
        assert err < err_t / 2, (l, err, err_t)  # J (out x in), not its transpose
    assert torch.equal(eng.lenses["jacobian"][eng.L - 1], torch.eye(eng.d))


def test_jacobian_seed_deterministic(eng):
    eng.call("lens_fit", {"kind": "jacobian", "n_prompts": 1, "n_probes": 3, "seed": 7})
    a = {l: t.clone() for l, t in eng.lenses["jacobian"].items()}
    eng.call("lens_fit", {"kind": "jacobian", "n_prompts": 1, "n_probes": 3, "seed": 7})
    assert all(torch.equal(a[l], eng.lenses["jacobian"][l]) for l in a)


def test_jacobian_lens_readout_and_dir_jlens(eng):
    eng.call("lens_fit", {"kind": "jacobian", "n_prompts": 2, "n_probes": 8})
    out = eng.call("lens", {"ctx": "c", "kind": "jacobian"})
    assert out["kind"] == "jacobian"
    assert out["per_layer"] == _manual_logit_lens(eng, "c", eng.lenses["jacobian"])
    assert out["control_logit"] == eng.call("lens", {"ctx": "c"})["per_layer"]
    # last layer: J = I, so the J-lens vector is the token's unembedding row
    eng.call("dir_jlens", {"name": "jl_last", "token": " Paris", "layer": eng.L - 1})
    t = eng._enc(" Paris")[0]
    assert torch.allclose(eng.dirs["jl_last"]["vec"], eng.W_U[t].float())
    eng.call("dir_jlens", {"name": "jl", "token": " Paris", "layer": 1})
    e = eng.dirs["jl"]
    assert e["kind"] == "dir" and e["layer"] == 1 and "dir_jlens" in e["how"]
    show = eng.call("dir_show", {"name": "jl"})
    assert show["kind"] == "dir" and "dir_jlens" in show["how"]
    # steer uses it unchanged (with a metric so run returns a metric value)
    r = eng.call("run", {"ctx": "m", "ivs": [{"kind": "steer", "layer": 1, "dir": "jl", "alpha": 4.0}]})
    assert r
    # dir_vocab defaults to the direction's own layer
    a = eng.call("dir_vocab", {"dir": "jl", "kind": "jacobian", "k": 5})
    b = eng.call("dir_vocab", {"dir": "jl", "kind": "jacobian", "k": 5, "layer": 1})
    assert a == b and a["layer"] == 1
    assert a["top"] == eng._vocab(eng.lenses["jacobian"][1] @ e["vec"], 5)["top"]
    assert a["control_logit"] == eng._vocab(e["vec"], 5)


def test_dir_jlens_rejects_multi_token_and_empty(eng):
    """A multi-token string silently used its first token (same vector as ' Paris'); an empty one raised IndexError."""
    eng.call("lens_fit", {"kind": "jacobian", "n_prompts": 1, "n_probes": 2})
    ids = eng._enc(" Parisianistically")
    assert len(ids) > 1
    with pytest.raises(LabError()):
        eng.call("dir_jlens", {"name": "multi", "token": " Parisianistically", "layer": 1})
    with pytest.raises(LabError()):
        eng.call("dir_jlens", {"name": "empty", "token": "", "layer": 1})


# ---------------------------------------------------------------- tuned
def test_tuned_lens_readout_matches_affine_math_and_kl_columns(eng):
    r = eng.call("lens_fit", {"kind": "tuned", "steps": 20, "lr": 3e-3})
    assert "estimate" not in r  # an exact fit, its quality reported by per_layer
    M = eng.lenses["tuned"]
    assert sorted(M) == list(range(eng.L)) and M[0].shape == (eng.d, eng.d + 1)
    assert torch.equal(M[eng.L - 1][:, : eng.d], torch.eye(eng.d)) and not M[eng.L - 1][:, eng.d].any()
    out = eng.call("lens", {"ctx": "c", "kind": "tuned"})
    assert out["per_layer"] == _manual_logit_lens(eng, "c", M)
    assert out["control_logit"] == eng.call("lens", {"ctx": "c"})["per_layer"]
    # per_layer columns: independent KL(final || lens) on the held-out prompts
    rows = eng._lens_rows(None, 32)
    hold = rows[len(rows) - max(1, len(rows) // 5):]
    Ls = list(range(eng.L - 1))
    lps, got = [], {l: [] for l in Ls}
    for x in hold:
        lp, g = eng._forward([x], [[]], capture={"resid": Ls}, lp_pos=[list(range(len(x)))])
        lps.append(lp[0])
        for l in Ls:
            got[l].append(g["resid"][l][0])
    tgt = torch.cat(lps)
    for row in r["per_layer"]:
        l = row[0]
        H = torch.cat(got[l])
        for col, T in ((1, M[l]), (2, None)):
            h = H if T is None else H @ T[:, : eng.d].T + T[:, eng.d]
            lp = torch.log_softmax(eng._logits(eng.hf.model.norm(h)).float(), -1)
            kl = float(torch.nn.functional.kl_div(lp, tgt, log_target=True, reduction="batchmean"))
            assert abs(kl - row[col]) < 2e-4, (l, col, kl, row[col])
    # dir_vocab through the tuned lens uses the linear part A_l (no bias) and keeps the logit control
    v = torch.randn(eng.d)
    eng.call("dir_save", {"name": "tv", "vector": v.tolist()})
    d = eng.call("dir_vocab", {"dir": "tv", "kind": "tuned", "layer": 0, "k": 6})
    assert d["top"] == eng._vocab(M[0][:, : eng.d] @ v, 6)["top"] and d["control_logit"] == eng._vocab(v, 6)


def test_tuned_training_reduces_train_kl(eng):
    """With default lr / steps, the fit should not be worse than the identity init on the prompts it was trained on."""
    eng.call("lens_fit", {"kind": "tuned"})
    rows = eng._lens_rows(None, 32)
    train = rows[: len(rows) - max(1, len(rows) // 5)]
    Ls = list(range(eng.L - 1))
    with torch.no_grad():
        H, tgt = eng._states(train, Ls)
        for l in Ls:
            assert float(eng._lens_kl(eng._lens_map("tuned", l, H[l]), tgt).mean()) <= \
                float(eng._lens_kl(H[l], tgt).mean()) + 1e-6


# ---------------------------------------------------------------- errors / state
def test_unfitted_and_unknown_kind_errors(tmp_path_factory):
    e = _engine(tmp_path_factory, "lensfresh")
    e.call("ctx_add", {"name": "c", "text": "hello world"})
    e.call("dir_save", {"name": "v", "vector": [0.1] * e.d})
    for op, a in (("lens", {"ctx": "c", "kind": "jacobian"}), ("dir_vocab", {"dir": "v", "kind": "tuned", "layer": 0}),
                  ("dir_jlens", {"name": "x", "token": " a", "layer": 0})):
        with pytest.raises(LabError(), match="lens_fit"):
            e.call(op, a)
    for op, a in (("lens", {"ctx": "c", "kind": "Tuned"}), ("dir_vocab", {"dir": "v", "kind": "nope", "layer": 0}),
                  ("lens_fit", {"kind": "logit"}), ("lens_fit", {"kind": "bogus"})):
        with pytest.raises(LabError()):
            e.call(op, a)
    assert e.call("info", {})["lenses"] == {}
    assert not (e.workdir / "lenses").exists() or not any((e.workdir / "lenses").iterdir())


def test_lens_negative_layer_with_fitted_kind(eng):
    """layers=[-1] works for the logit lens; with kind=tuned it raised a bare KeyError. Now it reads the same map as L-1."""
    eng.call("lens_fit", {"kind": "tuned", "steps": 1})
    assert eng.call("lens", {"ctx": "c", "layers": [-1]})["per_layer"]
    neg = eng.call("lens", {"ctx": "c", "kind": "tuned", "layers": [-1, -2]})["per_layer"]
    pos = eng.call("lens", {"ctx": "c", "kind": "tuned", "layers": [eng.L - 1, eng.L - 2]})["per_layer"]
    assert [r[1:] for r in neg] == [r[1:] for r in pos]
    # a direction without a layer needs layer= for a fitted kind (clear error, not KeyError / silent logit)
    eng.call("dir_save", {"name": "nolayer", "vector": [0.1] * eng.d})
    with pytest.raises(LabError(), match="layer"):
        eng.call("dir_vocab", {"dir": "nolayer", "kind": "tuned"})


def test_no_leaked_hooks_or_grad_state(eng):
    before = eng.call("lens", {"ctx": "m", "topk": 2})
    eng.call("lens_fit", {"kind": "jacobian", "n_prompts": 1, "n_probes": 2})
    eng.call("lens_fit", {"kind": "tuned", "steps": 2})
    assert not any(p.requires_grad for p in eng.hf.parameters())
    assert all(len(m._forward_hooks) == 0 for m in eng.layers)
    assert len(eng.hf.model.embed_tokens._forward_hooks) == 0
    assert eng.call("lens", {"ctx": "m", "topk": 2}) == before


def test_restart_reloads_both_kinds(eng):
    from interpctl.engine import Engine

    eng.call("lens_fit", {"kind": "jacobian", "n_prompts": 1, "n_probes": 2})
    eng.call("lens_fit", {"kind": "tuned", "steps": 1})
    e2 = Engine(MOCK_MODEL, device="cpu", workdir=str(eng.workdir))
    assert e2.call("info", {})["lenses"] == {"jacobian": list(range(eng.L)), "tuned": list(range(eng.L))}
    e2.call("ctx_add", {"name": "c", "text": "The capital of France is"})
    assert e2.call("lens", {"ctx": "c", "kind": "jacobian"})["per_layer"] == \
        eng.call("lens", {"ctx": "c", "kind": "jacobian"})["per_layer"]


def test_jacobian_fit_bf16(tmp_path_factory):
    """Real models run in bf16: the jacobian probes must match the activations' dtype."""
    e = _engine(tmp_path_factory, "lensbf16", dtype="bfloat16")
    r = e.call("lens_fit", {"kind": "jacobian", "n_prompts": 1, "n_probes": 2})
    assert r["estimate"] is True
    e.call("ctx_add", {"name": "c", "text": "hello world"})
    assert e.call("lens", {"ctx": "c", "kind": "jacobian"})["per_layer"]


def test_tuned_fit_and_readout_bf16(tmp_path_factory):
    e = _engine(tmp_path_factory, "lensbf16t", dtype="bfloat16")
    r = e.call("lens_fit", {"kind": "tuned", "steps": 2})
    assert len(r["per_layer"]) == e.L - 1
    e.call("ctx_add", {"name": "c", "text": "hello world"})
    assert e.call("lens", {"ctx": "c", "kind": "tuned"})["per_layer"]
