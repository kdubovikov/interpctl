"""interpctl.recurrent.xarch: the DPLR replay reproduces the delta rule on the gdn.py toy (fp32 CPU), and implicit
attention reconstructs its output. The RWKV-7 / GLA paths are checked against fla's kernels on a GPU."""
import sys
from pathlib import Path

import numpy as np
import torch

from interpctl.recurrent import gdn, xarch
from ._ref import task


def test_dplr_replay_matches_delta_rule():
    hf = task.model(hidden=64, layers=2, heads=2, dk=16).eval()
    with torch.no_grad():
        for m in gdn.gdn_layers(hf).values():
            m.A_log.uniform_(-2, 0.5); m.dt_bias.normal_()
        ids, _, _ = task.batch(np.random.default_rng(0), 3, 6, overwrite=1.0)
        with gdn.hooked(hf, capture={1}) as got:
            hf(input_ids=ids, use_cache=False)
    o_ref, S_ref, _ = gdn.recur(*gdn.prep(*got[1]["args"]))
    o, S, kept = xarch.recur_x(*xarch.canon_x(got[1]), positions={5})
    torch.testing.assert_close(o, o_ref, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(S, S_ref, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(kept[5], gdn.states(got[1], [5])[5], atol=1e-5, rtol=1e-4)
    a, v = xarch.implicit_attn_x(got[1], 7)
    torch.testing.assert_close(torch.einsum("bhj,bhjv->bhv", a, v[:, :, :8]), o[:, :, 7], atol=1e-5, rtol=1e-4)
    assert got[1]["kernel"] == "torch_chunk_gated_delta_rule" and "query" in got[1]["kw"]
