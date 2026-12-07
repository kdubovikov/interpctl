"""trace (nnsight escape hatch) and generate (interventions at every decoding step) on the random tiny Qwen3 (CPU, fp32)."""

import numpy as np
import pytest
import torch

from interpctl._util import MOCK_MODEL
from ._ctx import two_by_two

TEXT = "You are an agent in a room. You pick up the cd 1 from the desk 1. Thought: Am I holding the cd 1? Answer:"


@pytest.fixture(scope="module")
def eng(tmp_path_factory):
    pytest.importorskip("transformers")
    from interpctl.engine import Engine

    try:
        e = Engine(MOCK_MODEL, device="cpu", workdir=str(tmp_path_factory.mktemp("lab_trace")))
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")
    e.call("ctx_add", {"name": "g", "text": TEXT, "spans": {"obs": "You pick up the cd 1"}})
    g = torch.Generator().manual_seed(1)
    e.call("dir_save", {"name": "rd", "vector": torch.randn(e.d, generator=g).tolist()})
    e.call("dir_save", {"name": "rd2", "vector": torch.randn(e.d, generator=g).tolist()})
    return e


def steer(alpha, **kw):
    return {"kind": "steer", "layer": 1, "dir": "rd", "alpha": alpha, **kw}


def full_forward_lp(eng, ids, ivs):
    """Teacher-forced log-probs at every position of ids with ivs resolved on that sequence (the reference for decoding)."""
    c2 = {"name": "_tf", "ids": list(ids), "spans": {}}
    lp, got = eng._forward([c2["ids"]], [eng._resolve_ivs(c2, ivs)], capture={"resid": [2]}, lp_pos=[list(range(len(ids)))])
    return lp[0], got["resid"][2][0]


# ------------------------------------------------------------------ trace
def test_trace_disabled_by_default(eng):
    from interpctl.engine import LabError

    assert eng.allow_trace is False
    with pytest.raises(LabError, match="disabled"):
        eng.call("trace", {"code": "result = 1"})


def test_trace_reads_last_layer_residual(eng, monkeypatch):
    monkeypatch.setattr(eng, "allow_trace", True)
    L = eng.L - 1
    code = ("with model.trace(input_ids):\n"
            f"    h = model.model.layers[{L}].output\n"
            "    h = (h[0] if isinstance(h, tuple) else h).save()\n"
            "print('shape', tuple(h.shape))\n"
            "save = save_array(h[0], 'tr')\n"
            "result = {'last': h[0, -1], 'n': len(ids('g')), 'path': save}")
    r = eng.call("trace", {"code": code, "ctx": "g"})
    ref = eng._forward([eng.ctx["g"]["ids"]], [[]], capture={"resid": [L]})[1]["resid"][L][0]
    assert np.abs(np.array(r["result"]["last"]) - ref[-1].numpy()).max() < 1e-4
    assert r["result"]["n"] == ref.shape[0] and "shape" in r["stdout"]
    assert np.abs(np.load(r["result"]["path"]) - ref.numpy()).max() < 1e-4
    # text= variant, and the engine still works (weights/hooks untouched) afterwards
    r2 = eng.call("trace", {"code": "result = int(input_ids.shape[1])", "text": "hello world"})
    assert r2["result"] == len(eng._enc("hello world"))
    assert eng.hf.lm_head.weight.device.type == "cpu"
    after = eng._forward([eng.ctx["g"]["ids"]], [[]], capture={"resid": [L]})[1]["resid"][L][0]
    assert (after - ref).abs().max() == 0


def test_trace_errors_become_laberror(eng, monkeypatch):
    from interpctl.engine import LabError

    monkeypatch.setattr(eng, "allow_trace", True)
    with pytest.raises(LabError, match="ZeroDivisionError"):
        eng.call("trace", {"code": "result = 1/0"})
    with pytest.raises(LabError, match="did not set"):
        eng.call("trace", {"code": "x = 1"})
    with pytest.raises(LabError, match="not JSON"):
        eng.call("trace", {"code": "result = object()"})
    assert eng.call("trace", {"code": "result = float(torch.tensor(2.5))"})["result"] == 2.5
    entry = eng.call("journal", {"n": 1})["entries"][0]
    assert entry["op"] == "trace" and "code" in entry["args"]


# ------------------------------------------------------------------ generate
def hf_greedy(eng, ids, n):
    stop = [eng.tok.eos_token_id, eng.tok.convert_tokens_to_ids("<|im_end|>")]
    out = eng.hf.generate(input_ids=torch.tensor([ids]), max_new_tokens=n, do_sample=False, temperature=None, top_p=None, top_k=None,
                          eos_token_id=stop, pad_token_id=eng.tok.pad_token_id or 0)
    return out[0, len(ids):].tolist()


def test_generate_no_ivs_equals_hf_generate(eng):
    ids = eng.ctx["g"]["ids"]
    r = eng.call("generate", {"ctx": "g", "n": 12})
    ref = hf_greedy(eng, ids, 12)
    stop = (eng.tok.eos_token_id, eng.tok.convert_tokens_to_ids("<|im_end|>"))
    ref = ref[: next((i for i, t in enumerate(ref) if t in stop), len(ref))]
    assert r["tokens"] == [eng.tok.decode([t]) for t in ref] and r["text"] == eng.tok.decode(ref) and r["n_new"] == len(ref)
    assert r["text"] == eng._generate(eng.ctx["g"], [], 12)


def test_generate_alpha_zero_changes_nothing(eng):
    plain = eng.call("generate", {"ctx": "g", "n": 12})["text"]
    for kw in ({}, {"pos": "new"}, {"pos": "decision", "new": True}):
        assert eng.call("generate", {"ctx": "g", "n": 12, "ivs": [steer(0.0, **kw)]})["text"] == plain


def test_every_step_false_reproduces_engine_generate(eng):
    c = eng.ctx["g"]
    for ivs in ([steer(6.0)], [steer(6.0, pos="obs")], [{"kind": "ablate", "site": "head", "layer": 2, "head": 1, "pos": "all"}]):
        ref = eng._generate(c, eng._resolve_ivs(c, ivs), 12)
        assert eng.call("generate", {"ctx": "g", "n": 12, "ivs": ivs, "every_step": False})["text"] == ref
        assert eng.call("run", {"ctx": "g", "ivs": ivs, "generate": 12})["generation"] == ref
    # context-only positions: every_step makes no difference either (nothing reaches the new tokens)
    ivs = [steer(6.0, pos="obs")]
    assert eng.call("generate", {"ctx": "g", "n": 12, "ivs": ivs})["text"] == eng._generate(c, eng._resolve_ivs(c, ivs), 12)


def test_every_step_matches_one_shot_steer_on_whole_sequence(eng):
    """Decoding with a per-step steer at pos 'all' == teacher-forcing prompt+generation with the steer on every position."""
    ids = list(eng.ctx["g"]["ids"])
    T = len(ids)
    ivs = [steer(8.0)]
    r = eng.call("generate", {"ctx": "g", "n": 10, "ivs": ivs, "metric_each_step": {"a": " Yes", "b": " No"}})
    off = eng.call("generate", {"ctx": "g", "n": 10, "ivs": ivs, "every_step": False})
    assert r["text"] != off["text"] and r["n_new"] == 10  # the steer must matter at new tokens for this check to bite
    # recover generated ids from the per-token strings (re-encode each; checked against the joined text)
    gids = [eng._enc(t)[0] for t in r["tokens"]]
    assert eng.tok.decode(gids) == r["text"]
    lp, _ = full_forward_lp(eng, ids + gids, ivs)
    pred = [int(lp[T - 1 + k].argmax()) for k in range(len(gids))]
    assert pred == gids
    a, b = eng._enc(" Yes")[0], eng._enc(" No")[0]
    ref = [float(lp[T - 1 + k][a] - lp[T - 1 + k][b]) for k in range(len(gids))]
    assert np.abs(np.array(ref) - np.array(r["metric_each_step"][: len(ref)])).max() < 1e-4


def test_new_token_ranges_and_pos_new(eng):
    ids = list(eng.ctx["g"]["ids"])
    T = len(ids)
    plain = eng.call("generate", {"ctx": "g", "n": 10})["text"]
    for ivs, mask in (([steer(8.0, pos="new", new=[2, 5])], [2, 3, 4]), ([steer(8.0, pos="new")], range(10)),
                      ([steer(8.0, pos="decision", new=[3, 4])], [3])):
        r = eng.call("generate", {"ctx": "g", "n": 10, "ivs": ivs})
        assert r["text"] != plain
        gids = [eng._enc(t)[0] for t in r["tokens"]]
        # reference: the same steer expressed with absolute positions on the full sequence
        ctx_part = [T - 1] if ivs[0].get("pos") == "decision" else []
        ref_iv = [steer(8.0, pos=ctx_part + [T + k for k in mask])]
        lp, _ = full_forward_lp(eng, ids + gids, ref_iv)
        assert [int(lp[T - 1 + k].argmax()) for k in range(len(gids))] == gids
    # an out-of-range start is a no-op
    assert eng.call("generate", {"ctx": "g", "n": 10, "ivs": [steer(8.0, pos="new", new=[50, 60])]})["text"] == plain


def test_head_ablation_every_step_matches_one_shot(eng):
    ids = list(eng.ctx["g"]["ids"])
    T = len(ids)
    ivs = [{"kind": "scale", "site": "head", "layer": 2, "head": 1, "factor": 0.0, "pos": "all"}]
    r = eng.call("generate", {"ctx": "g", "n": 8, "ivs": ivs})
    gids = [eng._enc(t)[0] for t in r["tokens"]]
    lp, _ = full_forward_lp(eng, ids + gids, ivs)
    assert [int(lp[T - 1 + k].argmax()) for k in range(len(gids))] == gids


def test_probe_metric_each_step(eng):
    ids = list(eng.ctx["g"]["ids"])
    T = len(ids)
    ivs = [steer(8.0)]
    r = eng.call("generate", {"ctx": "g", "n": 6, "ivs": ivs, "metric_each_step": {"probe": "rd2", "layer": 2}})
    gids = [eng._enc(t)[0] for t in r["tokens"]]
    _, res = full_forward_lp(eng, ids + gids, ivs)
    v = eng.dirs["rd2"]["vec"]
    v = v / v.norm()
    ref = [float(res[T - 1 + k] @ v) for k in range(len(gids))]
    assert np.abs(np.array(ref) - np.array(r["metric_each_step"][: len(ref)])).max() < 1e-3
    # probe at layer 1 right after a steer at layer 1 along the probe itself: moves by exactly alpha at every step
    base = eng.call("generate", {"ctx": "g", "n": 1, "metric_each_step": {"probe": "rd", "layer": 1}})["metric_each_step"][0]
    st = eng.call("generate", {"ctx": "g", "n": 1, "ivs": [steer(5.0)], "metric_each_step": {"probe": "rd", "layer": 1}})["metric_each_step"][0]
    assert abs((st - base) - 5.0) < 1e-3


def test_generate_errors_and_state(eng):
    from interpctl.engine import LabError

    two_by_two(eng, "t")
    eng.call("dir_save", {"name": "rd3", "vector": [1.0] * eng.d})
    with pytest.raises(LabError):
        eng.call("generate", {"ctx": "t_TT", "n": 3, "ivs": [{"kind": "patch", "src": "t_FT", "layer": 1, "pos": "all", "new": True}]})
    with pytest.raises(LabError):
        eng.call("generate", {"ctx": "t_TT", "n": 3, "metric_each_step": "a_name"})  # a name, not a dict
    # patch with pos 'all' stays context-only under every_step (new defaults to false for patch)
    iv = [{"kind": "patch", "src": "t_FT", "layer": 1, "pos": "all"}]
    assert eng.call("generate", {"ctx": "t_TT", "n": 6, "ivs": iv})["text"] == eng.call("generate", {"ctx": "t_TT", "n": 6, "ivs": iv, "every_step": False})["text"]
    # hooks are removed and iv state does not leak: a plain generation after steered ones is unchanged
    p1 = eng.call("generate", {"ctx": "t_TT", "n": 6})["text"]
    eng.call("generate", {"ctx": "t_TT", "n": 6, "ivs": [steer(50.0)]})
    assert eng.call("generate", {"ctx": "t_TT", "n": 6})["text"] == p1
    assert eng.call("generate", {"ctx": "g", "n": 0})["n_new"] == 0


def test_subpatch_multi_position_generate(eng):
    """subpatch/patch with a [P,d] source over several positions: every_step=False == engine._generate; new tokens are never touched."""
    from interpctl.engine import LabError

    two_by_two(eng, "t")
    c = eng.ctx["t_FT"]
    for pos in ("obs", "all", "decision"):
        for dirs in ("rd", ["rd", "rd2"]):
            ivs = [{"kind": "subpatch", "src": "t_TT", "layer": 1, "dirs": dirs, "pos": pos}]
            ref = eng._generate(c, eng._resolve_ivs(c, ivs), 8)
            assert eng.call("generate", {"ctx": "t_FT", "n": 8, "ivs": ivs, "every_step": False})["text"] == ref
            assert eng.call("generate", {"ctx": "t_FT", "n": 8, "ivs": ivs, "every_step": True})["text"] == ref  # context-only by default
            assert eng.call("generate", {"ctx": "t_FT", "n": 8, "ivs": ivs, "metric_each_step": {"probe": "rd", "layer": 2}})["n_new"] >= 0
    with pytest.raises(LabError):
        eng.call("generate", {"ctx": "t_FT", "n": 3, "ivs": [{"kind": "subpatch", "src": "t_TT", "layer": 1, "dirs": "rd", "pos": "obs", "new": True}]})
    # multi-position head patch and a mean ablation over obs also stay consistent with _generate
    for iv in ({"kind": "patch", "site": "head", "head": 1, "src": "t_TT", "layer": 2, "pos": "obs"}, {"kind": "mean", "layer": 1, "over": ["t_TT", "t_FF"], "pos": "obs"}):
        assert eng.call("generate", {"ctx": "t_FT", "n": 8, "ivs": [iv]})["text"] == eng._generate(c, eng._resolve_ivs(c, [iv]), 8)


def test_stop_token_sets_stopped(eng):
    two_by_two(eng, "t")
    c = eng.ctx["t_TT"]
    first = eng.call("generate", {"ctx": "t_TT", "n": 4})["tokens"][1]
    stop_id = eng.tok.convert_tokens_to_ids(first) if first in eng.tok.get_vocab() else eng._enc(first)[0]
    old = eng.tok.eos_token_id
    eng.tok.eos_token_id = stop_id
    try:
        r = eng.call("generate", {"ctx": "t_TT", "n": 6})
    finally:
        eng.tok.eos_token_id = old
    assert r["stopped"] is True and r["n_new"] == 1
