"""Lenses on the random tiny Qwen3 (CPU): lens_fit tuned / jacobian, lens kind=, dir_vocab kind=, dir_jlens, controls."""
import pytest
import torch

from interpctl._util import MOCK_MODEL


@pytest.fixture(scope="module")
def eng(tmp_path_factory):
    pytest.importorskip("transformers")
    from interpctl.engine import Engine

    try:
        e = Engine(MOCK_MODEL, device="cpu", workdir=str(tmp_path_factory.mktemp("lens")))
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")
    e.call("ctx_add", {"name": "c", "text": "The capital of France is"})
    return e


def _lab_error():
    from interpctl.engine import LabError
    return LabError


def test_unfitted_raises_and_logit_default_unchanged(eng):
    with pytest.raises(_lab_error(), match="lens_fit"):
        eng.call("lens", {"ctx": "c", "kind": "tuned"})
    with pytest.raises(_lab_error(), match="lens_fit"):
        eng.call("dir_vocab", {"dir": [0.1] * eng.d, "kind": "jacobian", "layer": 1})
    with pytest.raises(_lab_error()):
        eng.call("lens", {"ctx": "c", "kind": "bogus"})
    with pytest.raises(_lab_error()):
        eng.call("lens_fit", {"kind": "logit"})
    r = eng.call("lens", {"ctx": "c", "topk": 2})
    assert "control_logit" not in r and len(r["per_layer"]) == eng.L
    assert eng.call("info", {})["lenses"] == {}


def test_tuned_fit_beats_identity_and_is_identity_at_init(eng):
    r0 = eng.call("lens_fit", {"kind": "tuned", "steps": 0})
    assert all(abs(row[1] - row[2]) < 1e-6 for row in r0["per_layer"])  # identity init == logit lens
    r = eng.call("lens_fit", {"kind": "tuned", "steps": 150, "lr": 3e-3})
    assert r["eval"] == "held-out" and r["layers"] == list(range(eng.L - 1))
    # the random mock model has near-uniform outputs, so check the fit where it was trained: it beats the identity control
    rows = eng._lens_rows(None, 32)[:-2]
    Ls = list(range(eng.L - 1))
    with torch.no_grad():
        H, tgt = eng._states(rows, Ls)
        kl = lambda kd: sum(float(eng._lens_kl(eng._lens_map(kd, l, H[l]), tgt).mean()) for l in Ls)
        assert kl("tuned") < kl("logit")
    assert len(r["per_layer"][0]) == 5
    assert eng.call("info", {})["lenses"]["tuned"] == list(range(eng.L))
    out = eng.call("lens", {"ctx": "c", "kind": "tuned", "topk": 2})
    ctl = eng.call("lens", {"ctx": "c", "topk": 2})
    assert out["control_logit"] == ctl["per_layer"] and out["kind"] == "tuned"
    # last layer is the identity: tuned == logit there
    assert out["per_layer"][-1] == ctl["per_layer"][-1]


def test_jacobian_estimator_converges_and_reports_samples(eng):
    few = eng.call("lens_fit", {"kind": "jacobian", "n_prompts": 1, "n_probes": 4, "seed": 1})
    assert few["estimate"] is True and few["verify"] and few["n_samples"] == 4
    J_few = {l: t.clone() for l, t in eng.lenses["jacobian"].items()}
    nm = 3 * eng.d // 4
    mid = eng.call("lens_fit", {"kind": "jacobian", "n_prompts": 1, "n_probes": nm, "seed": 2})
    J_mid = {l: t.clone() for l, t in eng.lenses["jacobian"].items()}
    ref = eng.call("lens_fit", {"kind": "jacobian", "n_prompts": 1, "seed": 3})  # default: exact
    J_ref = eng.lenses["jacobian"]
    assert mid["n_samples"] == nm and ref["exact"] and "estimate" not in ref and ref["n_probes"] == eng.d
    l = eng.L - 2
    err = lambda a: float((a[l] - J_ref[l]).norm() / J_ref[l].norm())
    assert err(J_mid) < err(J_few)
    assert torch.equal(J_ref[eng.L - 1], torch.eye(eng.d))


def test_jacobian_last_step_matches_exact(eng):
    """Layer L-2 -> L-1: J = I + d(block)/dh; check the estimate's trace/identity part against autograd on one prompt."""
    eng.call("lens_fit", {"kind": "jacobian", "n_prompts": 1, "seed": 5})
    J = eng.lenses["jacobian"][eng.L - 2]
    # h_{L-1} = h_{L-2} + block: the same-position term is ~identity and there are n of the n(n+1)/2 pairs (t' >= t)
    n = len(eng._lens_rows(None, 1)[0])
    assert abs(float(torch.diagonal(J).mean()) - 2 / (n + 1)) < 0.4 * 2 / (n + 1)


def test_jacobian_lens_dir_vocab_and_dir_jlens_steer(eng):
    eng.call("lens_fit", {"kind": "jacobian", "n_prompts": 3, "n_probes": 16})
    out = eng.call("lens", {"ctx": "c", "kind": "jacobian"})
    assert len(out["control_logit"]) == eng.L
    eng.call("dir_save", {"name": "v", "vector": torch.randn(eng.d).tolist()})
    r = eng.call("dir_vocab", {"dir": "v", "kind": "jacobian", "layer": 1, "k": 5})
    assert len(r["top"]) == 5 and "control_logit" in r
    with pytest.raises(_lab_error(), match="layer"):
        eng.call("dir_vocab", {"dir": "v", "kind": "jacobian"})
    eng.call("dir_jlens", {"name": "jl", "token": " Paris", "layer": 2})
    e = eng.dirs["jl"]
    t = eng._enc(" Paris")[0]
    h = torch.randn(eng.d)
    assert abs(float(e["vec"] @ h) - float(eng.W_U[t].float() @ (eng.lenses["jacobian"][2] @ h))) < 1e-3
    assert e.get("kind", "dir") == "dir"
    r = eng.call("run", {"ctx": "c", "ivs": [{"kind": "steer", "layer": 2, "dir": "jl", "alpha": 2.0}]}) \
        if eng.ctx["c"].get("metric") else eng.call("dir_vocab", {"dir": "jl"})
    assert r


def test_lenses_persist_across_restart(eng, tmp_path):
    from interpctl.engine import Engine

    eng.call("lens_fit", {"kind": "tuned", "steps": 2})
    e2 = Engine(MOCK_MODEL, device="cpu", workdir=str(eng.workdir))
    assert sorted(e2.lenses) == sorted(k for k in ("tuned", "jacobian") if (eng.workdir / "lenses" / f"{k}.pt").exists())
    assert torch.allclose(e2.lenses["tuned"][0], eng.lenses["tuned"][0])


def test_dataset_prompts(eng):
    eng.call("dataset_add", {"name": "lensds", "items": ["hello there my friend", "a b c d e f g", "one two three four"]})
    r = eng.call("lens_fit", {"kind": "tuned", "dataset": "lensds", "steps": 3})
    assert r["n_prompts"] == 3
