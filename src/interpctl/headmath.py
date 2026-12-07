"""What the head-internal ops (qk_attrib, head_qk, head_sources, composition, das) need to recompute one HF softmax attention
block by hand, read from the model's own modules and config rather than re-derived: per-head q/k norms (Qwen3) or none
(Llama), the score scale (`attn.scaling`: head_dim**-0.5, Gemma-2 query_pre_attn_scalar**-0.5), the attention logit softcap
(Gemma-2), the sliding window (Gemma-2's alternating local layers), projection biases, and the sandwich norms (Gemma-2: the
attention / MLP outputs are RMS-normalised before the residual add). RoPE always comes from the model's rotary module (the
position embeddings it passes to the layer, or `model.rotary_emb`), so rope scaling (llama3, yarn, ...) is whatever the model
does. Which families pass is `arch.describe(...).flags.head_math`."""

from __future__ import annotations

from types import SimpleNamespace

import torch


def norm_eps(nm) -> float:
    """eps of an RMSNorm module (Qwen / Llama: variance_epsilon; Gemma: eps)."""
    eps = getattr(nm, "variance_epsilon", getattr(nm, "eps", None))
    if eps is None:
        raise ValueError(f"{type(nm).__name__} has no eps")
    return float(eps)


def norm_weight(nm) -> torch.Tensor:
    """Effective elementwise weight g (fp32, cpu) of an RMSNorm: norm(x) = x / rms(x) * g. Qwen / Llama store g itself; Gemma
    stores w with g = 1 + w. Told apart by probing the module on a constant vector (norm(1) = g / sqrt(1 + eps)), so the
    convention is the module's own; the plain `weight` tensor is returned as is when it is g (bit-identical to reading it)."""
    w = nm.weight.detach().float().cpu()
    with torch.no_grad():
        y = nm.forward(torch.ones(1, w.shape[0], dtype=nm.weight.dtype, device=nm.weight.device))[0].float().cpu()  # no hooks
    y = y * (1 + norm_eps(nm)) ** 0.5
    tol = 1e-2 * float(1 + w.abs().max())
    e_w, e_1w = float((y - w).abs().max()), float((y - (1 + w)).abs().max())
    if e_w <= tol and e_w <= e_1w:
        return w
    if e_1w <= tol:
        return 1 + w
    raise ValueError(f"{type(nm).__name__}: neither x/rms*w nor x/rms*(1+w) (probe errors {e_w:.1e}, {e_1w:.1e})")


def rms_norm(x: torch.Tensor, nm) -> torch.Tensor:
    """nm(x) recomputed in fp32 on the cpu: x / sqrt(mean x^2 + eps) * g."""
    x = x.float()
    return x * torch.rsqrt((x ** 2).mean(-1, keepdim=True) + norm_eps(nm)) * norm_weight(nm)


def softcap(s: torch.Tensor, cap):
    """Gemma-2's attention logit softcap cap * tanh(s / cap) (as its eager attention); identity (the same tensor) without one."""
    return s if not cap else torch.tanh(s / cap) * cap


def bias(lin, rows: slice | None = None):
    b = getattr(lin, "bias", None)
    if b is None:
        return None
    b = b.detach().float().cpu()
    return b if rows is None else b[rows]


def layer(e, l: int) -> SimpleNamespace:
    """The pieces of decoder layer l the ops need (modules; plain numbers)."""
    lay = e.layers[l]
    att = lay.self_attn
    sandwich = hasattr(lay, "post_feedforward_layernorm")
    return SimpleNamespace(
        lay=lay, att=att, q_norm=getattr(att, "q_norm", None), k_norm=getattr(att, "k_norm", None),
        scale=float(att.scaling), softcap=getattr(att, "attn_logit_softcapping", None) or None,
        window=getattr(att, "sliding_window", None) or None, sandwich=sandwich,
        post_attn=lay.post_attention_layernorm if sandwich else None,  # Gemma-2: normalises o_proj's output before the add
        pre_mlp=lay.pre_feedforward_layernorm if sandwich else lay.post_attention_layernorm,
        post_mlp=lay.post_feedforward_layernorm if sandwich else None)


def allowed(mask, T: int) -> torch.Tensor:
    """[T, T] bool: may query i attend to key j, read from the 4-D attention mask the model passed to the attention module
    (eager: additive float mask, 0 = keep; sdpa: bool mask or None = plain causal). Single unpadded row."""
    causal = torch.ones(T, T, dtype=torch.bool).tril()
    if mask is None:
        return causal
    if not torch.is_tensor(mask) or mask.dim() != 4:
        raise ValueError(f"unsupported attention mask {type(mask).__name__}")
    m = mask[0, 0, :T, :T].detach().cpu()
    m = m if m.dtype == torch.bool else m.float() > torch.finfo(torch.float32).min / 2
    return m & causal


def window_mask(T: int, window, q0: int = 0) -> torch.Tensor:
    """[T - q0, T] bool causal (+ sliding-window) mask for queries q0..T-1 (HF: key j visible to query i iff j <= i and
    j > i - window)."""
    q = torch.arange(q0, T)[:, None]
    k = torch.arange(T)[None, :]
    m = k <= q
    return m & (k > q - window) if window else m
