"""interpctl.recurrent.rwkv7_readout on a pure-torch toy copy of fla's RWKV7Attention forward, fp32 CPU, random
weights (no fla, no pretrained model). The toy follows fla/layers/rwkv7.py line by line (token shift, x_* mixes, LoRAs,
kk / fused-k update, DPLR recurrence via xarch.recur_x, GroupNorm, gate_output_correction, o_proj).

The toy and gate_output_correction below are adapted from flash-linear-attention (MIT License, Copyright (c)
2023-2026 Songlin Yang, Yu Zhang, Zhiyuan Li); see THIRD_PARTY_NOTICES.md."""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from interpctl.recurrent import rwkv7_readout as T2  # noqa: E402
from interpctl.recurrent import xarch  # noqa: E402


@pytest.fixture(autouse=True)
def _no_grad():
    """These tests run without autograd; scoped to this module so other test files keep the default grad mode."""
    with torch.no_grad():
        yield


def gate_output_correction(o, r, k, r_k, v, g):           # fla's gate_output_correction_ref, verbatim
    correction_term = ((r * k * r_k.unsqueeze(0).unsqueeze(0)).sum(-1, keepdim=True) * v).view(o.shape)
    return (o + correction_term) * g


def lora(i, r, o, act, bias=True):
    return nn.Sequential(nn.Linear(i, r, bias=False), act, nn.Linear(r, o, bias=bias))


class ToyRWKV7Attention(nn.Module):
    def __init__(self, D=32, H=4, layer_idx=1):
        super().__init__()
        self.layer_idx, self.num_heads, self.head_dim, self.head_v_dim = layer_idx, H, D // H, D // H
        for n in "rwkvag":
            setattr(self, f"x_{n}", nn.Parameter(torch.rand(1, 1, D)))
        self.k_k, self.k_a = nn.Parameter(torch.rand(D)), nn.Parameter(torch.rand(D) + 0.5)
        self.r_k = nn.Parameter(torch.randn(H, D // H))
        self.r_proj, self.k_proj, self.v_proj, self.o_proj = (nn.Linear(D, D, bias=False) for _ in range(4))
        self.w_lora = lora(D, 8, D, nn.Tanh())
        self.a_lora = lora(D, 8, D, nn.Identity())
        self.g_lora = lora(D, 8, D, nn.Sigmoid(), bias=False)
        self.g_norm = nn.GroupNorm(H, D, eps=self.head_dim * 1e-5)
        with torch.no_grad():
            self.g_norm.weight.normal_(); self.g_norm.bias.normal_()

    def forward(self, x, kernel_out=None):
        B, T, D = x.shape
        delta = F.pad(x, (0, 0, 1, 0))[:, :-1] - x
        xr, xw, xk, xv, xa, xg = (x + delta * getattr(self, f"x_{n}") for n in "rwkvag")
        r = self.r_proj(xr)
        w = -0.6065306597126334 * self.w_lora(xw).sigmoid()
        k, v = self.k_proj(xk), self.v_proj(xv)
        a, g = self.a_lora(xa).sigmoid(), self.g_lora(xg)
        sh = lambda z: z.view(B, T, self.num_heads, -1)  # noqa: E731
        kk = F.normalize(sh(k * self.k_k), dim=-1)
        k = k.addcmul(k * (a - 1), self.k_a)
        r, w, k, a, v = map(sh, (r, w, k, a, v))
        tr = lambda z: z.transpose(1, 2)  # noqa: E731
        o, _, _ = xarch.recur_x(tr(r), tr(k), tr(v), tr(w).exp(), tr(kk * a), tr(-kk))
        o = o.transpose(1, 2)                                   # [B,T,H,dv]
        self.cap = {"o": o, "r": r, "k": k, "v": v}
        o = self.g_norm(o.reshape(B * T, D)).view(B, T, D)
        o = gate_output_correction(o, r, k, self.r_k, v, g)
        return self.o_proj(o)


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.layers = nn.ModuleList([ToyRWKV7Attention(layer_idx=i) for i in range(2)])

    def forward(self, x):
        for m in self.layers:
            x = x + m(x)
        return x


@pytest.fixture(scope="module")
def toy():
    torch.manual_seed(1)
    return Toy().eval(), torch.randn(3, 9, 32)


def test_readout_reconstructs_layer_output(toy):
    hf, x = toy
    m = hf.layers[0]
    out = m(x)
    c = m.cap
    for t in (0, 4, 8):
        rec = T2.readout(m, c["o"][:, t], x, t, c["r"][:, t], c["k"][:, t], c["v"][:, t])
        err = float((rec - out[:, t]).norm() / out[:, t].norm())
        assert err <= 1e-5, err
    # the bonus matters: without it (xarch.rwkv7_readout) the reconstruction is off
    z = xarch.rwkv7_gate(m, x)[:, 8]
    approx = xarch.rwkv7_readout(m, c["o"][:, 8], z)
    assert float((approx - out[:, 8]).norm() / out[:, 8].norm()) > 1e-3


def test_key_shift_recompute(toy):
    hf, x = toy
    m = hf.layers[1]
    m(x)
    pos = torch.tensor([[2, 5, 8]] * 3)
    k = T2.key_shift_ablated(m, x, pos, drop_prev=False)
    ref = m.cap["k"][torch.arange(3)[:, None], pos]
    assert float((k - ref).abs().max()) < 1e-6
    k0 = T2.key_shift_ablated(m, x, pos, drop_prev=True)
    assert float((k0 - ref).abs().max()) > 1e-4


def test_override_identity_and_patches(toy):
    hf, x = toy
    clean = hf(x)
    m1 = hf.layers[1]
    c = {n: z.clone() for n, z in m1.cap.items()}
    pos = torch.full((3, 1), 6)
    # identity: own r into the bonus, own pre into the head output
    with T2.override(hf, record={1: pos}) as rec:
        y = hf(x)
    assert float((y - clean).abs().max()) < 1e-5
    pre_clean = rec[1]
    with T2.override(hf, r={1: (pos, c["r"][:, 6:7], None)}, pre={1: (pos, pre_clean, None)}):
        y = hf(x)
    assert float((y - clean).abs().max()) < 1e-5
    # r override in the bonus only: layer-1 output at 6 = readout with the new r in the bonus, kernel output unchanged
    r2 = torch.randn_like(c["r"][:, 6:7])
    with T2.override(hf, r={1: (pos, r2, [1, 3])}):
        y = hf(x)
    rr = c["r"][:, 6].clone(); rr[:, [1, 3]] = r2[:, 0, [1, 3]]
    x1 = x + hf.layers[0](x)
    pre = T2.pre_gate(m1, c["o"][:, 6], c["r"][:, 6], c["k"][:, 6], c["v"][:, 6])
    pre = pre + T2.bonus(rr, c["k"][:, 6], c["v"][:, 6], m1.r_k) - T2.bonus(c["r"][:, 6], c["k"][:, 6], c["v"][:, 6], m1.r_k)
    want = x1[:, 6] + T2.readout(m1, c["o"][:, 6], x1, 6, None, None, None, pre=pre)
    assert float((y[:, 6] - want).abs().max()) < 1e-5
    assert float((y[:, :6] - clean[:, :6]).abs().max()) == 0.0
    # pre override of one head
    p2 = torch.randn(3, 1, 4, 8)
    with T2.override(hf, pre={1: (pos, p2, [2])}):
        y = hf(x)
    pre = T2.pre_gate(m1, c["o"][:, 6], c["r"][:, 6], c["k"][:, 6], c["v"][:, 6])
    pre[:, 2] = p2[:, 0, 2]
    want = x1[:, 6] + T2.readout(m1, None, x1, 6, None, None, None, pre=pre)
    assert float((y[:, 6] - want).abs().max()) < 1e-5
