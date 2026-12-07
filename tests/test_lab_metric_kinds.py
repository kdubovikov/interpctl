"""On the CPU mocks: per-context iv lists in head_stats (one call for N pairs,
each with its own src), path_patch with a head-statistic metric (the ["mixer", l] receiver into a reader's query), the K-way
log-prob metric of `run` / sweeps, and the call-level `precision` (unrounded metrics)."""

import numpy as np
import pytest
import torch

from .test_lab_head_geometry import _ctxs, eng, qiv, stat  # noqa: F401

ENT = [4, 7, 10, 13, 16]
TOK = [5, 17, 99, 250, 1000]


# ---------------------------------------------------------------------------------------------------- fix 1: per-context ivs
def test_head_stats_per_context_ivs_equal_one_call_per_context(eng):
    names = _ctxs(eng, 5)
    ent = [f"e{j}" for j in range(len(ENT))]
    qis = [0, 1, 2, 3, 4]
    per = [[qiv(1, "decision", src=names[(i + 1) % 5])] for i in range(3)] + [[], None]  # a swap from the next context; two clean rows
    r = eng.op_head_stats(names, layers=[1], entries=ent, queried=qis, ivs=per, batch=2)
    z, Q = np.load(r["array"]), np.load(r["array_q"])
    clean = eng.op_head_stats(names, layers=[1], entries=ent, queried=qis, batch=2)
    Qc = np.load(clean["array_q"])
    for i, n in enumerate(names):
        one = eng.op_head_stats([n], layers=[1], entries=ent, queried=qis[i], ivs=per[i])
        z1 = np.load(one["array"])
        assert np.abs(np.load(one["array_q"])[0] - Q[i]).max() <= 1e-6
        for s in ("share", "load_mean", "gamma_obs"):
            assert z[s][i] == pytest.approx(z1[s][0], rel=1e-4, abs=2e-5, nan_ok=True), (n, s)
        want = Qc[(i + 1) % 5] if i < 3 else Qc[i]  # the swapped row reads with its partner's own clean q_t
        assert np.abs(Q[i] - want).max() <= 1e-5 * max(1.0, np.abs(want).max())
    assert np.abs(Q[0] - Qc[0]).max() > 1e-4
    from interpctl.engine import LabError

    with pytest.raises(LabError, match="one list per context"):
        eng.op_head_stats(names, layers=[1], entries=ent, queried=0, ivs=per[:3])
    flat = eng.op_head_stats(names[:2], layers=[1], entries=ent, queried=0, ivs=[qiv(1, "decision", src=names[2])])  # one list for all
    assert np.abs(np.load(flat["array_q"]) - Qc[2][None]).max() <= 1e-5 * max(1.0, np.abs(Qc[2]).max())


def test_path_patch_takes_a_head_statistic_metric(eng):
    """Senders = every head (+ MLP) of layer 0, receiver ["mixer", 1] at every position: layer 1's input is the plain patch's, so
    a layer-1 head statistic equals the head statistic under the plain patch of the same senders; src == dst gives 0."""
    m = stat("load_mean", l=1, h=1, pos=[23])
    has_mlp = eng.arch.mlp[0] is not None
    S = [[0, h] for h in range(eng.H)] + ([["mlp", 0]] if has_mlp else [])
    r = eng.call("path_patch", {"src": "r_src", "dst": "r_dst", "senders": S, "receivers": [["mixer", 1]], "metric": m,
                                "precision": "full"})
    c = eng.ctx["r_dst"]
    ivs = [{"kind": "patch", "site": "head", "layer": 0, "head": h, "pos": "all", "src": "r_src"} for h in range(eng.H)]
    ivs += [{"kind": "patch", "site": "mlp", "layer": 0, "pos": "all", "src": "r_src"}] if has_mlp else []
    want = eng._eval_metric(c, m, [eng._resolve_ivs(c, ivs)])[0]
    assert abs(r["effect"]) > 1e-4 and r["m_patched"] == pytest.approx(want, abs=1e-5)
    same = eng.op_path_patch("r_dst", "r_dst", S, [["mixer", 1]], metric=m)
    assert same["effect"] == 0.0
    from interpctl.engine import LabError

    with pytest.raises(LabError, match="head statistic"):
        eng.op_path_patch("r_src", "r_dst", [[0, 0]], "logits", metric=m)


# ---------------------------------------------------------------------------------------------------- fix 2: K-way log-probs
def test_logprobs_metric_in_run_and_sweeps(eng):
    c = eng.ctx["r_dst"]
    m = {"logprobs": TOK, "target": 1}
    iv = qiv(1, [23], src="r_src")
    r = eng.call("run", {"ctx": "r_dst", "metric": m, "ivs": [iv], "precision": "full"})
    lp = eng._forward([c["ids"]] * 2, [[], eng._resolve_ivs(c, [iv])])[0]
    for key, row in (("logprobs", 0), ("logprobs_intervened", 1)):
        want = lp[row][-1][TOK].double().numpy()
        assert np.abs(np.array(r[key]) - want).max() <= 1e-6
    want = lp[1][-1][TOK].double().numpy()
    assert r["metric_intervened"] == pytest.approx(want[1] - np.delete(want, 1).max(), abs=1e-6)
    assert r["metric"] == pytest.approx(r["logprobs"][1] - max(np.delete(r["logprobs"], 1)), abs=1e-12)
    rounded = eng.call("run", {"ctx": "r_dst", "metric": m})
    assert rounded["logprobs"] == [round(x, 4) for x in r["logprobs"]]
    k = eng.call("kernel_sweep", {"src": "r_src", "dst": "r_dst", "arg": "q", "pos": [23], "heads": [[1, h] for h in range(eng._karg_heads(1, "q"))],
                                  "together": True, "metric": m, "precision": "full"})
    assert k["m_dst"] == pytest.approx(r["metric"], abs=1e-6)
    pos3 = eng.call("run", {"ctx": "r_dst", "metric": {**m, "pos": 20}, "precision": "full"})
    assert np.abs(np.array(pos3["logprobs"]) - eng._forward([c["ids"]], [[]], lp_pos=[[20]])[0][0][0][TOK].double().numpy()).max() <= 1e-6
    from interpctl.engine import LabError

    for bad, msg in (({"logprobs": [5]}, ">= 2"), ({"logprobs": TOK, "target": 9}, "target"), ({"logprobs": [5, 10**9]}, "token id"),
                     ({"logprobs": TOK, "pos": [20, 23]}, "one position")):
        with pytest.raises(LabError, match=msg):
            eng._eval_metric(c, bad, [[]])
    with pytest.raises(LabError, match="log-prob metric"):  # readout-only paths refuse it
        eng._readout_plan(c, m)


# ---------------------------------------------------------------------------------------------------- fix 3: precision
def test_precision_full_is_unrounded_everywhere(eng):
    c = eng.ctx["r_dst"]
    m = stat("load_mean", l=1, h=1)
    exact = eng._eval_metric(c, m, [[]])[0]
    assert eng.call("run", {"ctx": "r_dst", "metric": m})["metric"] == round(exact, 4)
    assert eng.call("run", {"ctx": "r_dst", "metric": m, "precision": 7})["metric"] == round(exact, 7)
    assert eng.call("run", {"ctx": "r_dst", "metric": m, "precision": "full"})["metric"] == exact
    heads = [[0, h] for h in range(eng._karg_heads(0, "q"))]
    f = eng.call("kernel_sweep", {"src": "r_src", "dst": "r_dst", "arg": "q", "pos": [23], "heads": heads, "metric": m,
                                  "precision": "full"})
    d = eng.call("kernel_sweep", {"src": "r_src", "dst": "r_dst", "arg": "q", "pos": [23], "heads": heads, "metric": m})
    assert [x[2] for x in d["per_head"]] == [round(x[2], 3) for x in f["per_head"]]
    assert any(x[2] != round(x[2], 6) for x in f["per_head"])  # the sweep's own 3-decimal summary is lifted too
    if eng.arch.kind[0] != "ssd":  # state ivs: delta / DPLR layers only
        s = eng.call("state_sweep", {"ctx": "r_dst", "entries": [10], "layers": [0], "metric": m, "precision": "full"})
        want = eng._eval_metric(c, m, [eng._resolve_ivs(c, [{"kind": "state", "layer": 0, "entries": [10], "at": "end"}])])[0] - exact
        assert s["change"][0] == pytest.approx(want, abs=1e-6)
    from interpctl.engine import LabError

    for bad in ("3", -1, 2.5, True):
        with pytest.raises(LabError, match="precision"):
            eng.call("run", {"ctx": "r_dst", "metric": m, "precision": bad})
    assert eng._prec is None  # reset after a refused call too
