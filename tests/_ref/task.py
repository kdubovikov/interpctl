"""MQAR (multi-query associative recall) for the E0 pure-GDN toy, and the toy model itself.

Sequence: <bos> k_1 v_1 ... k_n v_n <sep> q_1 .. q_m. Keys are distinct (except one deliberate overwrite pair, see
below); each q_i is a key from the context and the target at q_i is its value. With `overwrite`, one key appears a
second time later in the pair list with a different value, it is always queried, and the target is the later value.
Vocab: 0 <pad>, 1 <bos>, 2 <sep>, keys K0.., values after them.
"""
from __future__ import annotations
import numpy as np
import torch

NK = NV = 64
BOS, SEP, K0 = 1, 2, 3
V0 = K0 + NK
VOCAB = V0 + NV


def model(hidden=128, layers=2, heads=4, dk=32, seed=0):
    from transformers import Qwen3NextConfig, Qwen3NextForCausalLM
    torch.manual_seed(seed)
    cfg = Qwen3NextConfig(
        vocab_size=VOCAB, hidden_size=hidden, num_hidden_layers=layers, intermediate_size=2 * hidden,
        layer_types=["linear_attention"] * layers, linear_num_key_heads=heads, linear_num_value_heads=heads,
        linear_key_head_dim=dk, linear_value_head_dim=dk, linear_conv_kernel_dim=4, num_experts=0,
        mlp_only_layers=list(range(layers)), num_attention_heads=heads, num_key_value_heads=heads,
        head_dim=dk, tie_word_embeddings=False, max_position_embeddings=512, pad_token_id=0)
    return Qwen3NextForCausalLM(cfg)


def batch(rng, B, n, m=8, overwrite=0.0):
    """ids [B,T], labels [B,T] (-100 off query positions), meta: list of dicts per row with
    keys (token per pair), vpos (position of each pair's value token), ow (pair index overwritten, its stale and fresh
    value positions) or None."""
    ids, labels, meta = [], [], []
    for _ in range(B):
        keys = rng.permutation(NK)[:n]
        vals = rng.integers(0, NV, n)
        seq, vpos = [BOS], []
        for kk, vv in zip(keys, vals):
            seq += [K0 + kk, V0 + vv]
            vpos.append(len(seq) - 1)
        ow = None
        if rng.random() < overwrite and n >= 2:
            i = int(rng.integers(0, n - 1))            # re-assign key i later: insert after a random later pair
            j = int(rng.integers(i + 1, n + 1))
            newv = int((vals[i] + rng.integers(1, NV)) % NV)
            at = 1 + 2 * j
            seq[at:at] = [K0 + keys[i], V0 + newv]
            vpos = [p + 2 if p >= at else p for p in vpos]
            ow = {"i": i, "stale": vpos[i], "fresh": at + 1, "old": int(vals[i]), "new": newv}
            vals = vals.copy(); vals[i] = newv
        seq.append(SEP)
        qs = list(rng.choice(n, min(m, n), replace=False))
        if ow and ow["i"] not in qs:
            qs[0] = ow["i"]
        lab = [-100] * len(seq)
        for qi in qs:
            seq.append(K0 + keys[qi]); lab.append(V0 + vals[qi])
        ids.append(seq); labels.append(lab)
        meta.append({"keys": [int(x) for x in keys], "vals": [int(x) for x in vals], "vpos": vpos, "ow": ow,
                     "qs": [int(x) for x in qs], "sep": len(lab) - len(qs) - 1})
    T = max(map(len, ids))
    pad = lambda rows, v: torch.tensor([r + [v] * (T - len(r)) for r in rows])
    return pad(ids, 0), pad(labels, -100), meta


@torch.no_grad()
def accuracy(hf, ids, labels, **hook):
    from interpctl.recurrent.gdn import hooked
    with hooked(hf, **hook):
        logits = hf(input_ids=ids.to(hf.device), use_cache=False).logits
    mask = labels != -100
    return (logits.argmax(-1).cpu()[mask] == labels[mask]).float().mean().item()
