"""fla Gated DeltaNet under autograd (gdn.install_grad_ref / arch.grad_kernels): the torch reference that replaces fla's
chunk kernel takes fla's raw arguments (in-kernel gate, beta sigmoid, GVA, state_v_first) and matches the sequential
recurrence in values and gradients. CPU: the fla kernel is a stand-in with fla's signature."""
import inspect
import types
from types import SimpleNamespace

import torch

from interpctl import arch
from interpctl.recurrent import gdn


def fla_like(q, k, v, g, beta, scale=None, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False,
             use_beta_sigmoid_in_kernel=False, allow_neg_eigval=False, state_v_first=False, cu_seqlens=None, **kwargs):
    return "fla", None


SIG = inspect.signature(fla_like)


def raw(B=2, T=70, H=2, HV=4, dk=8, dv=6, seed=0):
    """fla GatedDeltaNet's call: raw gate input a, raw beta logits, A_log / dt_bias (T > 64: two reference chunks)."""
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g, dtype=torch.float32)
    return dict(q=r(B, T, H, dk), k=r(B, T, H, dk), v=r(B, T, HV, dv), g=r(B, T, HV), beta=r(B, T, HV),
                A_log=r(HV) * 0.5, dt_bias=r(HV), use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True,
                use_gate_in_kernel=True, state_v_first=True)


def seq(a, S0=None):
    """The sequential recurrence (gdn.recur) on the same arguments; state returned [B, HV, dv, dk] (state_v_first)."""
    o, S, _ = gdn.recur(*gdn.prep(*gdn.canon(gdn.flat(SIG.bind(**a)))),
                        initial_state=None if S0 is None else S0.transpose(-1, -2))
    return o.transpose(1, 2), S.transpose(-1, -2)


def test_reference_matches_recurrence():
    for neg in (False, True):
        a = {**raw(), "allow_neg_eigval": neg}
        o, S = gdn.ref_call(SIG, **a, output_final_state=True)
        o2, S2 = seq(a)
        torch.testing.assert_close(o, o2, atol=2e-5, rtol=1e-4)
        torch.testing.assert_close(S, S2, atol=2e-5, rtol=1e-4)
        assert gdn.ref_call(SIG, **a)[1] is None


def test_reference_split_with_initial_state():
    """Two calls chained through the (state_v_first) final state equal one call: the lab's state writes split this way."""
    a = raw()
    o, S = gdn.ref_call(SIG, **a, output_final_state=True)
    p = 37
    cut = lambda lo, hi: {n: (x[:, lo:hi] if n in ("q", "k", "v", "g", "beta") else x) for n, x in a.items()}
    o1, S1 = gdn.ref_call(SIG, **cut(0, p), output_final_state=True)
    o2, S2 = gdn.ref_call(SIG, **cut(p, None), initial_state=S1, output_final_state=True)
    torch.testing.assert_close(torch.cat([o1, o2], 1), o, atol=2e-5, rtol=1e-4)
    torch.testing.assert_close(S2, S, atol=2e-5, rtol=1e-4)


def test_reference_gradients_match_recurrence():
    a = raw(T=40)
    leaves = ("q", "k", "v", "g", "beta", "A_log", "dt_bias")
    w = torch.randn(a["q"].shape[0], a["q"].shape[1], a["v"].shape[2], a["v"].shape[3], generator=torch.Generator().manual_seed(1))
    grads = []
    for f in (lambda x: gdn.ref_call(SIG, **x)[0], lambda x: seq(x)[0]):
        with torch.enable_grad():               # (an earlier test in the session may leave grad mode off)
            x = {n: (t.clone().requires_grad_(True) if n in leaves else t) for n, t in a.items()}
            grads.append(torch.autograd.grad((f(x) * w).sum(), [x[n] for n in leaves]))
    for n, g1, g2 in zip(leaves, *grads):
        torch.testing.assert_close(g1, g2, atol=1e-4, rtol=1e-3, msg=n)


def test_grad_kernels_switches_installed_kernel():
    mod = types.ModuleType("fake_gated_deltanet")
    mod.chunk_gated_delta_rule = fla_like
    gdn.install_grad_ref(mod)
    f = mod.chunk_gated_delta_rule
    gdn.install_grad_ref(mod)                    # idempotent
    assert mod.chunk_gated_delta_rule is f and inspect.signature(f) == SIG
    a = raw(T=5)
    assert f(**a)[0] == "fla"
    with arch.grad_kernels(SimpleNamespace(family="fla_delta")):
        with arch.grad_kernels(SimpleNamespace(family="fla_delta")):   # nested (an op inside an op)
            pass
        o, _ = f(**a)
        torch.testing.assert_close(o, seq(a)[0], atol=2e-5, rtol=1e-4)
    assert f(**a)[0] == "fla"
    with arch.grad_kernels(SimpleNamespace(family="hf_softmax")):
        assert f(**a)[0] == "fla"
