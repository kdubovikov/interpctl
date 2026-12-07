"""CPU toy tests for interpctl.recurrent.kvmask: a 2-layer pre-norm transformer whose attention calls a
module-level `flash_attn_func`, as fla.layers.attn.Attention does. No pretrained weights."""
from __future__ import annotations
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from interpctl.recurrent import kvmask as KM  # noqa: E402

flash_attn_func = None          # replaced by KM.attend, exactly as in fla.layers.attn
D, H, L, V, T, B = 32, 4, 2, 50, 12, 3


def rope(x):
    d = x.shape[-1]
    inv = 1.0 / (10000 ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
    fr = torch.outer(torch.arange(x.shape[1], dtype=torch.float32), inv)
    c, s = fr.cos()[None, :, None], fr.sin()[None, :, None]
    x1, x2 = x[..., :d // 2], x[..., d // 2:]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], -1)


class Attn(nn.Module):
    def __init__(self, i):
        super().__init__()
        self.layer_idx = i
        self.q_proj, self.k_proj, self.v_proj, self.o_proj = (nn.Linear(D, D, bias=False) for _ in range(4))

    def forward(self, x):
        b, t, _ = x.shape
        q, k, v = (p(x).view(b, t, H, D // H) for p in (self.q_proj, self.k_proj, self.v_proj))
        q, k = rope(q), rope(k)
        o = sys.modules[__name__].flash_attn_func(q, k, v, causal=True, window_size=(-1, -1))
        return self.o_proj(o.reshape(b, t, D))


class Block(nn.Module):
    def __init__(self, i):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.attn = Attn(i)
        self.mlp = nn.Sequential(nn.Linear(D, 2 * D), nn.GELU(), nn.Linear(2 * D, D))

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.mlp(self.n2(x))


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(V, D)
        self.layers = nn.ModuleList(Block(i) for i in range(L))
        self.head = nn.Linear(D, V, bias=False)

    def forward(self, ids):
        x = self.emb(ids)
        for b in self.layers:
            x = b(x)
        return self.head(x)


@pytest.fixture(scope="module")
def setup():
    torch.manual_seed(0)
    KM.install(sys.modules[__name__])
    m = Toy().eval()
    hs = KM.track(m)
    ids = torch.randint(0, V, (B, T))
    yield m, ids
    for h in hs:
        h.remove()


def run(m, ids, **kw):
    with torch.no_grad(), KM.edit(**kw) as cap:
        return m(ids), dict(cap)


def test_clean_matches_sdpa(setup):
    m, ids = setup
    lg, _ = run(m, ids)
    mod = sys.modules[__name__]

    def sdpa(q, k, v, causal=True, window_size=(-1, -1)):
        return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                              is_causal=True).transpose(1, 2)
    mod.flash_attn_func = sdpa
    with torch.no_grad():
        ref = m(ids)
    KM.install(mod)
    assert (lg - ref).abs().max() < 1e-5


def test_identity_edits_exact(setup):
    m, ids = setup
    lg, cap = run(m, ids, capture={l: {"pos": torch.arange(T).expand(B, T), "what": ("q", "k", "v", "o")}
                                   for l in range(L)})
    nomask = {l: [(torch.full((B, 2), -1), torch.zeros(B, dtype=torch.long), None)] for l in range(L)}
    lg2, _ = run(m, ids, mask=nomask)
    assert torch.equal(lg, lg2)                                    # masking nothing == clean, bit for bit
    late = {l: [(torch.tensor([[1, 2]] * B), torch.full((B,), T), None)] for l in range(L)}
    assert torch.equal(lg, run(m, ids, mask=late)[0])              # P beyond the last query == clean
    allpos = torch.arange(T).expand(B, T)
    args = {l: {n: (allpos, cap[l][n], None) for n in "qkv"} for l in range(L)}
    assert torch.equal(lg, run(m, ids, args=args)[0])              # q / k / v overrides with own values
    out = {l: (allpos, cap[l]["o"], [0, 2]) for l in range(L)}
    assert torch.equal(lg, run(m, ids, out=out)[0])


def test_mask_all_equals_zeroed_reads(setup):
    m, ids = setup
    P = torch.tensor([5, 7, 9])
    allk = torch.arange(T).expand(B, T)
    _, cap = run(m, ids, mask={1: [(allk, P, None)]}, capture={1: {"pos": torch.arange(T).expand(B, T), "what": ("o",)}})
    o = cap[1]["o"]
    for b in range(B):
        assert o[b, P[b]:].abs().max() == 0
        assert o[b, :P[b]].abs().max() > 0
    # the same as zeroing that layer's per-head output from P on
    zero = torch.zeros(B, T, H, D // H)
    pos = torch.stack([torch.where(torch.arange(T) >= P[b], torch.arange(T), torch.tensor(-1)) for b in range(B)])
    lg_m, _ = run(m, ids, mask={1: [(allk, P, None)]})
    lg_z, _ = run(m, ids, out={1: (pos, zero, None)})
    assert (lg_m - lg_z).abs().max() < 1e-6


def test_mask_is_exact_renormalisation(setup):
    m, ids = setup
    kpos = torch.tensor([[1, 2], [3, -1], [0, 4]])
    P = torch.tensor([4, 6, 5])
    heads = [1, 3]
    allpos = torch.arange(T).expand(B, T)
    _, c0 = run(m, ids, capture={0: {"pos": allpos, "what": ("q", "k", "v", "o")}})
    _, c1 = run(m, ids, mask={0: [(kpos, P, heads)]}, capture={0: {"pos": allpos, "what": ("o", "p")}})
    q, k, v = (c0[0][n].transpose(1, 2) for n in "qkv")             # [B,H,T,d]
    s = q @ k.transpose(-1, -2) / (D // H) ** 0.5
    bad = torch.ones(T, T, dtype=torch.bool).triu(1).repeat(B, H, 1, 1)
    for b in range(B):
        for kk in kpos[b]:
            if kk >= 0:
                for h in heads:
                    bad[b, h, P[b]:, kk] = True
    ref = (s.masked_fill(bad, float("-inf")).softmax(-1) @ v).transpose(1, 2)
    assert (c1[0]["o"] - ref).abs().max() < 1e-6
    # untouched heads and rows before P are exactly clean
    for b in range(B):
        assert torch.equal(c1[0]["o"][b, :, [0, 2]], c0[0]["o"][b, :, [0, 2]])
        assert torch.equal(c1[0]["o"][b, :P[b]], c0[0]["o"][b, :P[b]])
        for kk in kpos[b]:
            if kk >= 0:
                assert c1[0]["p"][b, heads][:, P[b]:, kk].abs().max() == 0
    assert torch.allclose(c1[0]["p"].sum(-1), torch.ones(B, H, T))


def test_capture_rows_and_donor_q_patch(setup):
    m, ids = setup
    t = torch.full((B, 1), T - 1)
    donor = ids.clone()
    donor[:, 3] = (donor[:, 3] + 1) % V
    _, cd = run(m, donor, capture={1: {"pos": t, "what": ("q",)}})
    lg_h, ch = run(m, ids, capture={1: {"pos": t, "what": ("p", "o")}})
    lg_p, cp = run(m, ids, args={1: {"q": (t, cd[1]["q"], [2])}}, capture={1: {"pos": t, "what": ("p", "o")}})
    assert ch[1]["p"].shape == (B, H, 1, T)
    # only head 2's read at t changes; every earlier position's logits are the host's
    assert torch.equal(cp[1]["o"][:, :, [0, 1, 3]], ch[1]["o"][:, :, [0, 1, 3]])
    assert not torch.equal(cp[1]["o"][:, :, 2], ch[1]["o"][:, :, 2])
    assert torch.equal(lg_p[:, :-1], lg_h[:, :-1])
