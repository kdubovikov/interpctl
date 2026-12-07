"""On the CPU mocks (mock-linear, mock-mamba2): (3) a kernel iv whose `value` is already
the full [positions, heads, dh] shape is used as given, with no `_cached` reference forward of the context; (4) head_stats
partition=true: sum |a| and sum a v of the read split into the queried group / the other groups / every other position."""

import numpy as np
import pytest
import torch

from interpctl.ops_state import eff_keys_rows

from .test_lab_head_geometry import ENT, _ctxs, canon, eng, qiv  # noqa: F401


def _lp(e, name, ivs):
    c = e.ctx[name]
    return e._forward([c["ids"]], [e._resolve_ivs(c, ivs)], lp_pos=[list(range(len(c["ids"])))])[0][0]


def test_full_shape_kernel_value_needs_no_reference_forward(eng, monkeypatch):
    names = _ctxs(eng, 4)  # names[0] and names[3] have the same length
    n, l, t = names[0], 1, 20
    hs = [0, 2] if eng._karg_heads(l, "q") > 2 else [0]
    src = eng._cached(names[3], "k:q", l)[[t]][:, hs]  # [1, Hs, dk]: the partner's q at t
    ref = _lp(eng, n, [qiv(l, [t], heads=hs, src=names[3])])
    eng.cache.clear()
    calls = []
    real = eng._cached
    monkeypatch.setattr(eng, "_cached", lambda *a: calls.append(a) or real(*a))
    for v in (src, src.numpy(), src.tolist()):  # tensor, array, nested list
        got = _lp(eng, n, [qiv(l, [t], heads=hs, value=v)])
        assert torch.equal(got, ref)
    assert calls == []  # no reference forward of the host
    _lp(eng, n, [qiv(l, [t], heads=hs, value=src[0, 0].tolist())])  # [dh]: broadcast, needs the reference shape
    assert calls and calls[0][:2] == (n, "k:q")
    from interpctl.engine import LabError

    with pytest.raises(LabError, match="does not broadcast"):
        eng._resolve_ivs(eng.ctx[n], [qiv(l, [t], heads=hs, value=[1.0, 2.0, 3.0])])
    bad = torch.zeros(1, len(hs), src.shape[-1] + 1)  # full rank, wrong dh: refused at the write
    with pytest.raises(RuntimeError):
        _lp(eng, n, [qiv(l, [t], heads=hs, value=bad)])


@pytest.mark.parametrize("groups", ["single", "pairs"])
def test_head_stats_partition_sums_to_the_read(eng, groups):
    names = _ctxs(eng, 3)
    ent = [f"e{j}" for j in range(len(ENT))] if groups == "single" else [[p, p + 1] for p in ENT]
    qis = [2, 0, 4]
    r = eng.op_head_stats(names, entries=ent, queried=qis, batch=2, bounds=False, partition=True)
    z = np.load(r["array"])
    A, AV = z["part_abs_a"], z["part_av"]
    assert A.shape == (3, eng.L, eng.H, 3) and AV.shape[:4] == (3, eng.L, eng.H, 3)
    for i, n in enumerate(names):
        c = eng.ctx[n]
        t = len(c["ids"]) - 1
        for l in range(eng.L):
            _, cn = canon(eng, n, l)
            T = cn[1].shape[2]
            K = eff_keys_rows(cn, torch.tensor([t]), torch.arange(T)[None].clamp(max=t))[0]  # [H, T, dk]
            a = (K * cn[0][0, :, t, None]).sum(-1) * (torch.arange(T) <= t)  # [H, T]
            gp = [ENT[g] for g in range(len(ENT))] if groups == "single" else None
            pos = [[p] for p in gp] if gp else [[p, p + 1] for p in ENT]
            qp = pos[qis[i]]
            op = sorted({p for j, g in enumerate(pos) if j != qis[i] for p in g})
            rest = [j for j in range(t + 1) if j not in qp and j not in op]
            want = torch.stack([a[:, qp].abs().sum(-1), a[:, op].abs().sum(-1), a[:, rest].abs().sum(-1)], -1)
            assert np.abs(A[i, l] - want.numpy()).max() <= 1e-5 * max(1.0, float(want.abs().max()))
            o_t = (a[..., None] * cn[2][0]).sum(1)  # [H, dv] (= the kernel's o_t up to recon, checked by recon_rel_err)
            assert np.abs(AV[i, l].sum(1) - o_t.numpy()).max() <= 1e-5 * max(1.0, float(o_t.abs().max()))
            if groups == "single":  # the queried |a| and the city share are head_stats' own columns
                assert np.allclose(A[i, l, :, 0], np.abs(z["a_q"][i, l]), rtol=1e-4, atol=1e-6)
                sh = A[i, l, :, 0] / np.maximum(A[i, l, :, 0] + A[i, l, :, 1], 1e-30)
                assert np.allclose(sh, z["share"][i, l], rtol=1e-4, atol=1e-6)
    assert r["recon_rel_err_max"] <= 1e-5
    from interpctl.engine import LabError

    with pytest.raises(LabError, match="needs recon"):
        eng.op_head_stats(names, entries=ent, queried=qis, recon=False, partition=True)
    plain = np.load(eng.op_head_stats(names, entries=ent, queried=qis, batch=2, bounds=False)["array"])
    assert "part_av" not in plain and np.array_equal(plain["share"], z["share"])
