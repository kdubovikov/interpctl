"""Gated DeltaNet state hook (interpctl.recurrent.gdn) on a random pure-GDN Qwen3-Next toy, fp32 CPU."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from interpctl.recurrent import gdn
from ._ref import task


@pytest.fixture(scope="module")
def setup():
    hf = task.model(hidden=64, layers=2, heads=2, dk=16).eval()
    with torch.no_grad():                       # random init has near-zero gates; spread them so the test bites
        for m in gdn.gdn_layers(hf).values():
            m.A_log.uniform_(-2, 0.5); m.dt_bias.normal_()
    ids, _, meta = task.batch(np.random.default_rng(0), 3, 6, overwrite=1.0)
    return hf, ids, meta


def logits(hf, ids, **hook):
    with torch.no_grad(), gdn.hooked(hf, **hook) as got:
        return hf(input_ids=ids, use_cache=False).logits, got


def test_replay_matches_kernel(setup):
    hf, ids, _ = setup
    _, got = logits(hf, ids, capture={0, 1})
    mod = sys.modules[type(gdn.gdn_layers(hf)[0]).__module__]
    for l in (0, 1):
        q, k, v, g, b = got[l]["args"]
        ref, _ = mod.torch_chunk_gated_delta_rule(q, k, v, g, b, use_qk_l2norm_in_kernel=True)
        o, _, _ = gdn.recur(*gdn.prep(q, k, v, g, b))
        torch.testing.assert_close(o.transpose(1, 2), ref.float(), atol=1e-5, rtol=1e-4)


def test_identity_and_split_writes_are_noops(setup):
    hf, ids, _ = setup
    clean, _ = logits(hf, ids)
    for p in (0, 1, 5, ids.shape[1] - 1):
        out, _ = logits(hf, ids, writes={0: [(p, lambda S: S)], 1: [(p, lambda S: S), (p + 1, lambda S: S)]})
        torch.testing.assert_close(out, clean, atol=1e-5, rtol=1e-4)


def test_write_changes_later_positions_only(setup):
    hf, ids, _ = setup
    clean, _ = logits(hf, ids)
    out, _ = logits(hf, ids, writes={1: [(4, lambda S: S + 0.5)]})
    torch.testing.assert_close(out[:, :4], clean[:, :4])
    assert (out[:, 4:] - clean[:, 4:]).abs().max() > 1e-3


def test_set_state_from_replay(setup):
    """Replacing S at p by the replayed S_{p-1} of the same run is a no-op: replay and kernel agree on the state."""
    hf, ids, _ = setup
    clean, got = logits(hf, ids, capture={1})
    S = gdn.states(got[1], [6])[6]
    out, _ = logits(hf, ids, writes={1: [(7, lambda _: S)]})
    torch.testing.assert_close(out, clean, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("erase", [True, False])
def test_implicit_attention_reconstructs_output(setup, erase):
    hf, ids, _ = setup
    _, got = logits(hf, ids, capture={1}, mode="delta" if erase else "linear")
    q, k, v, g, b = gdn.prep(*got[1]["args"])
    o, _, _ = gdn.recur(q, k, v, g, b, erase=erase)
    for t in (0, 5, ids.shape[1] - 1):
        a = gdn.implicit_attn(got[1], t, erase=erase)
        torch.testing.assert_close(torch.einsum("bhj,bhjv->bhv", a, v[:, :, : t + 1]), o[:, :, t], atol=1e-5, rtol=1e-4)


def test_readout_matches_layer_output(setup):
    """readout(S_t^T q_t, z_t) equals the GatedDeltaNet module's output at t."""
    hf, ids, _ = setup
    m = gdn.gdn_layers(hf)[1]
    outs = {}
    h = m.register_forward_hook(lambda mod, a, out: outs.__setitem__("y", out))
    _, got = logits(hf, ids, capture={1})
    h.remove()
    t = 6
    q = gdn.prep(*got[1]["args"])[0]
    S = gdn.states(got[1], [t])[t]
    o = torch.einsum("bhk,bhkv->bhv", q[:, :, t], S)
    z = gdn.gate_z(m, got[1]["x"])[:, t]
    torch.testing.assert_close(gdn.readout(m, o, z), outs["y"][:, t], atol=1e-5, rtol=1e-4)
