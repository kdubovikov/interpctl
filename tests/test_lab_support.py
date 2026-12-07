"""Support matrix (docs/support_matrix.md): every lab op on every laptop-buildable family (tiny random models, CPU, fp32)
runs, refuses with a LabError, or is listed; none crashes, leaks state or fails its identity; the committed results in
docs/bench/support/mock_<family>.json match the code (regenerate with scripts/gen_support_matrix.py --run). Plus the
inert-edit check: edits a normalisation layer cancels are reported by edit_check_inert."""

import json
from pathlib import Path

import pytest

pytest.importorskip("transformers")
from interpctl import support  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "docs" / "bench" / "support"
BAD = ("crash", "broken", "check_error", "no_case")


def _engine(fam, tmp_path):
    why = support.unavailable(support.FAMILIES[fam][1])
    if why:
        pytest.skip(why)
    try:
        return support.engine_for(fam, str(tmp_path))
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")


@pytest.mark.parametrize("fam", list(support.FAMILIES))
def test_support(fam, tmp_path):
    e = _engine(fam, tmp_path)
    res = support.run_all(e)
    assert set(res["ops"]) == set(support.registry(e)), "every registered op is run"
    bad = {op: (r["status"], r.get("error") or r.get("identity") or r.get("leak")) for op, r in res["ops"].items() if r["status"] in BAD}
    assert not bad, bad
    ref = DATA / f"mock_{fam}.json"
    assert ref.exists(), f"no committed results for {fam}: run scripts/gen_support_matrix.py --run {fam}"
    old = {op: r["status"] for op, r in json.loads(ref.read_text())["ops"].items()}
    new = {op: r["status"] for op, r in res["ops"].items()}
    drift = {op: (old.get(op), new.get(op)) for op in set(old) | set(new) if old.get(op) != new.get(op)}
    assert not drift, f"support changed (committed, now): {drift}; run scripts/gen_support_matrix.py --run {fam}"


def _inert(e, param, tol=1e-4, **region):
    e.call("edit_begin", {"name": "n"})
    try:
        e.call("edit_apply", {"name": "n", "kind": "scale", "param": param, "factor": 2.0, **region})
        return e.call("edit_check_inert", {"name": "n", "ctxs": ["p", "q"], "tol": tol, "precision": "full"})
    finally:
        e.call("edit_rollback", {"name": "n"})


@pytest.mark.parametrize("fam", ["gemma2", "qwen3", "llama"])
def test_edit_check_inert_detects_norm_cancelled_edits(fam, tmp_path):
    """Gemma-2: doubling a whole o_proj is undone by the post-attention RMSNorm; Qwen3: doubling one head's q_proj rows is
    undone by q_norm; Llama has neither norm, so the same q_proj edit is live. A one-head o_proj edit is live everywhere
    (Gemma-2's norm rescales the whole layer output, so it cannot undo a change of direction). Gemma-2 needs tol 2e-3 on
    this tiny random model: its attention outputs have mean square ~5e-4, so the norm's eps (1e-6) leaves a 0.2% residue
    (measured 7.9e-4 in log-prob; real checkpoints have far larger outputs)."""
    e = _engine(fam, tmp_path)
    support.setup(e)
    o = support._oproj_name(e, 1)
    q = o.replace("o_proj", "q_proj")
    whole_o, head_q = _inert(e, o, tol=2e-3 if fam == "gemma2" else 1e-4), _inert(e, q, rows=f"0:{e._hd(1)}")
    one_head_o = _inert(e, o, cols=f"0:{e._hd(1)}")
    assert whole_o["delta_fro"] > 0 and head_q["delta_fro"] > 0
    assert whole_o["cancelled"] is (fam == "gemma2"), whole_o["max_abs_dlogp"]
    assert head_q["cancelled"] is (fam == "qwen3"), head_q["max_abs_dlogp"]
    assert one_head_o["inert"] is False and one_head_o["max_abs_dlogp"] > 1e-3
    if whole_o["inert"]:
        assert max(whole_o["max_resid_rel_per_layer"]) < 2e-3  # the same eps residue in the residual stream
    assert support.maxdiff(support.lp_all(e, "p"), support.setup(e)["lp0"]) == 0  # rolled back bit-exactly


def test_edit_check_inert_needs_session(tmp_path):
    from interpctl.engine import LabError

    e = _engine("qwen3", tmp_path)
    support.setup(e)
    with pytest.raises(LabError):
        e.call("edit_check_inert", {})
