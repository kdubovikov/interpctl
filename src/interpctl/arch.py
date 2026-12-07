"""Architecture adapter: where the lab finds heads, MLPs, norms and caches in each model family.

`load` builds the families the plain HF path cannot run (fla DeltaNet / Gated DeltaNet / RWKV-7 / transformer, HF Mamba2)
and returns None for everything else, so today's HF path and the mocks are untouched. `describe(hf)` names the modules the
engine hooks (`mixer`, `oproj` = whose input is the per-head output, `mlp`, `ln_attn`, `ln_mlp`, per layer) and the flags
the ops check before they run (`Engine._need`). Families: hf_softmax (today), hf_linear (HF Qwen3-Next, pure linear
layers), hf_mamba2, fla_delta (DeltaNet, GDN), fla_rwkv7, fla_softmax (fla transformer), fla_gla (GLA: loaded and run as a model;
no kernel / state ops yet).
"""

from __future__ import annotations

import contextlib
import functools
import importlib
import sys
from types import SimpleNamespace


FLA_TYPES = {"delta_net": "fla_delta", "gated_deltanet": "fla_delta", "rwkv7": "fla_rwkv7", "transformer": "fla_softmax", "gla": "fla_gla"}
LOAD_RENAMES = {"gla": {r"g_norm_swish_gate": "g_norm"}}  # checkpoint key -> fla 0.6 name (fla-hub GLA stores the output norm under the old name)


class UnloadedKeys(ValueError):
    """A checkpoint whose keys do not all land in the built model (W7law: GLA's output norm silently left at init)."""


def check_loaded(model: str, info: dict) -> dict:
    """Refuse a load that left checkpoint keys unused or model weights at their init (missing / unexpected / mismatched keys),
    except keys matching the regex in LAB_ALLOW_UNLOADED (set it only after checking those tensors, e.g. an unused all-zero
    `attn.D`). Returns the load report kept on the engine (`info`)."""
    import os
    import re

    allow = os.environ.get("LAB_ALLOW_UNLOADED")
    rep = {k: sorted(str(x) for x in info.get(k) or ()) for k in ("missing_keys", "unexpected_keys", "mismatched_keys")}
    left = {k: [x for x in v if not (allow and re.search(allow, x))] for k, v in rep.items()}
    if any(left.values()):
        raise UnloadedKeys(f"{model}: checkpoint and model do not match, weights would be left unloaded / at init: "
                           + "; ".join(f"{k} {v[:6]}{' ...' if len(v) > 6 else ''} ({len(v)})" for k, v in left.items() if v)
                           + ". Rename keys (arch.LOAD_RENAMES) or, after checking those tensors, set LAB_ALLOW_UNLOADED=<regex>")
    return {**rep, "allowed": allow, "unmatched": sum(len(v) for v in rep.values())}

MOCK_LINEAR, MOCK_MAMBA2, MOCK_HYBRID = "mock-linear", "mock-mamba2", "mock-hybrid"  # HF Qwen3-Next with two linear layers; HF Mamba2;
# HF Qwen3.5 linear / full / linear with 4 x 16 linear heads and 2 x 32 softmax heads (CPU, torch paths)
MOCK_FLA = {"mock-fla-delta": "delta_net", "mock-fla-gdn": "gated_deltanet", "mock-fla-rwkv7": "rwkv7",
            "mock-fla-transformer": "transformer"}  # tiny random fla models (need fla + CUDA)
MOCKS = (MOCK_LINEAR, MOCK_MAMBA2, MOCK_HYBRID, *MOCK_FLA)



def _fla_post(hf, mt):
    """The loader's changes to a built fla model: sequential kernels (chunk kernels run TF32 dots, ~1e-3)."""
    if mt in ("delta_net", "gated_deltanet"):
        for lay in hf.model.layers:
            lay.attn.mode = "fused_recurrent"
        if mt == "gated_deltanet":  # the layer runs chunk whenever grad is enabled; grad_kernels points it at the torch reference
            from .recurrent import gdn

            gdn.install_grad_ref(sys.modules["fla.layers.gated_deltanet"])
    elif mt == "gla":
        for lay in hf.model.layers:
            if hasattr(lay.attn, "mode"):
                lay.attn.mode = "fused_recurrent"
    elif mt == "rwkv7":
        from .recurrent import xarch

        xarch.exact_kernels()  # fla.layers.rwkv7 picks chunk_rwkv7 for T >= 64; swap in the exact fused-recurrent kernel
    return hf


def _fla_import(mt):
    importlib.import_module("fla")
    # fla's Attention (the transformer; the softmax layers of the m-a-p GDN hybrids) raises without flash-attn; kvmask.attend
    # is the explicit fp32 softmax. Installed before any model is built (pure linear models never call it).
    from .recurrent import kvmask

    kvmask.install(importlib.import_module("fla.layers.attn"))


flash_attn_func = None  # kvmask.attend once an HF hybrid is loaded; the lab dispatcher wraps this name (ops_state._kv_wrap)
KV_IMPL = "lab_kv"


def _lab_kv(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kw):
    """HF attention interface of the hybrids' softmax layers: q / k / v [B, H, T, D] (post-norm, post-RoPE) -> this module's
    flash_attn_func (kvmask.attend, [B, T, H, D] layout, causal; right-padded rows need no mask). A cached decode step
    (Tq != Tk, generate) runs plain SDPA; no iv acts there."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    if query.shape[2] != key.shape[2]:
        return ALL_ATTENTION_FUNCTIONS["sdpa"](module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kw)
    assert scaling is None or abs(scaling * query.shape[-1] ** 0.5 - 1) < 1e-6, f"kvmask.attend scales by 1/sqrt(D), got {scaling}"
    return sys.modules[__name__].flash_attn_func(*(x.transpose(1, 2) for x in (query, key, value)), causal=True), None


def is_hf_hybrid(cfg: dict) -> bool:
    """HF config dict (or its text_config) with both linear and full attention layers (Qwen3.5; not Gemma's sliding / full)."""
    lt = (cfg.get("text_config") or cfg).get("layer_types") or []
    return "linear_attention" in lt and "full_attention" in lt


def hf_hybrid_post(hf):
    """Route an HF hybrid's softmax layers through kvmask.attend (attention interface "lab_kv")."""
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, sdpa_mask
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    global flash_attn_func
    from .recurrent import kvmask

    flash_attn_func = flash_attn_func or kvmask.attend
    ALL_ATTENTION_FUNCTIONS.register(KV_IMPL, _lab_kv)
    ALL_MASK_ATTENTION_FUNCTIONS.register(KV_IMPL, sdpa_mask)
    hf.set_attn_implementation(KV_IMPL)
    return hf


def load(model: str, td):
    """(tokenizer, model) for fla families and HF Mamba2, else None (the engine's HF path loads it). Both are loaded with the
    load report and refused when any checkpoint key is left unused or any weight missing (check_loaded); the report is
    `model.lab_load_info`."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, PretrainedConfig

    try:
        cfg = PretrainedConfig.get_config_dict(model)[0]
        mt = cfg.get("model_type")
    except Exception:  # not a loadable name: the HF path reports why
        return None
    if is_hf_hybrid(cfg):  # Qwen3.5: the text model (vision / MTP keys are ignored by the class, not counted as unmatched)
        hf, info = AutoModelForCausalLM.from_pretrained(model, dtype=td, output_loading_info=True)
        hf = hf_hybrid_post(hf)
    elif mt == "mamba2":  # `import fla` registers fla's own mamba2 over the Auto mapping (other weight names)
        from transformers import Mamba2ForCausalLM

        hf, info = Mamba2ForCausalLM.from_pretrained(model, dtype=td, output_loading_info=True)
    elif mt in FLA_TYPES:
        _fla_import(mt)  # before building: registers the model types / swaps the attention kernel
        kw = {"key_mapping": LOAD_RENAMES[mt]} if mt in LOAD_RENAMES else {}
        hf, info = AutoModelForCausalLM.from_pretrained(model, dtype=td, fuse_norm=False, output_loading_info=True, **kw)  # fused norms add the residual inside
        hf = _fla_post(hf, mt)
    else:
        return None
    hf.lab_load_info = check_loaded(model, info)
    return AutoTokenizer.from_pretrained(model), hf


def mock(name: str, vocab: int, pad: int | None = None):
    """Random tiny model for tests (caller seeds, moves to device / dtype)."""
    if name == MOCK_LINEAR:
        from transformers import Qwen3NextConfig, Qwen3NextForCausalLM

        cfg = Qwen3NextConfig(vocab_size=vocab, hidden_size=64, num_hidden_layers=2, intermediate_size=128,
                              layer_types=["linear_attention"] * 2, linear_num_key_heads=2, linear_num_value_heads=2,
                              linear_key_head_dim=16, linear_value_head_dim=16, linear_conv_kernel_dim=4, num_experts=0,
                              mlp_only_layers=[0, 1], num_attention_heads=2, num_key_value_heads=2, head_dim=16,
                              tie_word_embeddings=False, max_position_embeddings=4096, pad_token_id=pad)
        hf = Qwen3NextForCausalLM(cfg)
        for lay in hf.model.layers:  # spread the gates so decay and erase matter
            lay.linear_attn.A_log.uniform_(-2, 0.5)
            lay.linear_attn.dt_bias.normal_()
        return hf
    if name == MOCK_HYBRID:
        from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

        cfg = Qwen3_5TextConfig(vocab_size=vocab, hidden_size=64, num_hidden_layers=3, intermediate_size=128,
                                layer_types=["linear_attention", "full_attention", "linear_attention"], linear_num_key_heads=2,
                                linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16, linear_conv_kernel_dim=4,
                                num_attention_heads=2, num_key_value_heads=1, head_dim=32, tie_word_embeddings=False,
                                max_position_embeddings=4096, pad_token_id=pad)
        hf = Qwen3_5ForCausalLM(cfg)
        for lay in hf.model.layers:
            if hasattr(lay, "linear_attn"):
                lay.linear_attn.A_log.uniform_(-2, 0.5)
                lay.linear_attn.dt_bias.normal_()
        return hf_hybrid_post(hf)
    if name == MOCK_MAMBA2:
        from transformers import Mamba2Config, Mamba2ForCausalLM

        return Mamba2ForCausalLM(Mamba2Config(vocab_size=vocab, hidden_size=64, num_hidden_layers=2, num_heads=4, head_dim=32,
                                              expand=2, state_size=16, n_groups=1, chunk_size=16, pad_token_id=pad))
    mt = MOCK_FLA[name]
    _fla_import(mt)
    import fla.models as fm

    kw = dict(vocab_size=vocab, hidden_size=64, num_hidden_layers=2, fuse_norm=False, fuse_cross_entropy=False, pad_token_id=pad)
    cls, cfg = {"delta_net": (fm.DeltaNetForCausalLM, lambda: fm.DeltaNetConfig(num_heads=2, **kw)),
                "gated_deltanet": (fm.GatedDeltaNetForCausalLM, lambda: fm.GatedDeltaNetConfig(num_heads=2, head_dim=32, expand_v=1.0, **kw)),
                "rwkv7": (fm.RWKV7ForCausalLM, lambda: fm.RWKV7Config(head_dim=32, **kw)),
                "transformer": (fm.TransformerForCausalLM, lambda: fm.TransformerConfig(num_heads=4, num_kv_heads=2, **kw))}[mt]
    return _fla_post(cls(cfg()), mt)


# ---------------------------------------------------------------------------------------------------- nnsight / nnterp
def wrap(hf, tok=None, device=None):
    """The nnsight view of a built model: an nnterp `StandardizedTransformer` for HF families (one module vocabulary:
    `layers[i].self_attn / linear_attn / mlp / input_layernorm ...`, `embed_tokens`, `norm`, `lm_head`) and a plain
    `nnsight.NNsight` for fla models (nnterp does not know them). Both wrap `hf` in place (`nn._module is hf`): weights edited
    on `hf` are what the wrapper runs, and wrapping installs no hooks. `device` must be passed: without it nnsight dispatches
    the model to the best available accelerator."""
    if type(hf).__module__.startswith("fla."):
        from nnsight import NNsight

        return NNsight(hf)
    from nnterp import StandardizedTransformer

    return StandardizedTransformer(hf, tokenizer=tok, device=device if device is not None else next(hf.parameters()).device)


def _nn_kind(mixer) -> str:
    """Layer kind from the nnterp envoy class of its sequence mixer: softmax attention, gated delta rule, or Mamba-2 SSD."""
    import nnterp

    if isinstance(mixer, nnterp.Attention):
        return "softmax"
    if isinstance(mixer, nnterp.LinearAttention):
        return "delta"
    if isinstance(mixer, nnterp.StateSpace):
        return "ssd"
    raise ValueError(f"{type(mixer._module).__name__}: a sequence mixer that is neither softmax attention, a gated delta rule nor "
                     f"Mamba-2 SSD; the lab has no adapter for it")


def _nn_paths(nn, l, lay):
    """Like `_paths`, from nnterp's standard names: the envoys of layer l's mixer (`self_attn` / `linear_attn`), output
    projection (`o_proj` / `out_proj`), MLP and the two norms, each as a dotted path relative to the decoder layer."""
    env = nn.layers[l]

    def first(root, *names):
        for n in names:
            try:
                return getattr(root, n)
            except AttributeError:
                continue
        return None

    def rel(e):
        return None if e is None else next(n for n, m in lay.named_modules() if m is e._module)
    mix = first(env, "self_attn", "linear_attn")
    if mix is None:
        raise ValueError(f"layer {l} ({type(lay).__name__}) has no sequence mixer under nnterp's names (self_attn / linear_attn)")
    kind = _nn_kind(mix)
    return dict(mixer=rel(mix), oproj=rel(first(mix, "o_proj", "out_proj")), mlp=rel(first(env, "mlp")),
                ln_attn=rel(first(env, "input_layernorm", "norm")), ln_mlp=rel(first(env, "post_attention_layernorm")), kind=kind)


# ---------------------------------------------------------------------------------------------------- description
def _paths(lay, fam):
    """Attribute paths (relative to the decoder layer) of the modules the engine hooks, and the layer's kind (fla families;
    HF families come from nnterp's names: `_nn_paths`)."""
    if fam.startswith("fla"):
        rw = fam == "fla_rwkv7"
        soft = fam == "fla_softmax" or type(lay.attn).__name__ == "Attention"  # m-a-p hybrids: fla Attention at config.attn["layers"]
        return dict(mixer="attn", oproj="attn.o_proj", mlp="ffn" if rw else "mlp", ln_attn="attn_norm",
                    ln_mlp="ffn_norm" if rw else "mlp_norm",
                    kind="softmax" if soft else {"fla_delta": "delta", "fla_rwkv7": "dplr", "fla_gla": "gla"}[fam])
    lin = hasattr(lay, "linear_attn")  # HF: softmax layers (self_attn) and Qwen3-Next linear layers
    m = "linear_attn" if lin else "self_attn"
    return dict(mixer=m, oproj=m + (".out_proj" if lin else ".o_proj"), mlp="mlp", ln_attn="input_layernorm",
                ln_mlp="post_attention_layernorm", kind="delta" if lin else "softmax")


def _get(lay, path):
    return None if path is None else functools.reduce(getattr, path.split("."), lay)


def _state_elems(fam, mix, c, H, hd):
    """Elements of one recurrent layer's cache row: the state matrix plus short-conv windows / token-shift inputs."""
    if fam == "hf_linear":
        kd = c.linear_num_key_heads * c.linear_key_head_dim
        return H * c.linear_key_head_dim * hd + (2 * kd + H * hd) * c.linear_conv_kernel_dim
    if fam == "hf_mamba2":
        inter = c.num_heads * c.head_dim
        return H * hd * c.state_size + (inter + 2 * c.n_groups * c.state_size) * c.conv_kernel
    dk = getattr(mix, "head_k_dim", None) or getattr(mix, "head_dim", None) or hd
    if fam == "fla_rwkv7":
        return H * dk * hd + 2 * c.hidden_size  # token-shift inputs of attn and ffn
    conv = getattr(mix, "conv_size", 4) * (2 * getattr(mix, "key_dim", H * dk) + H * hd) if getattr(mix, "use_short_conv", False) else 0
    return H * dk * hd + conv


HEAD_MATH_TYPES = ("llama", "gemma2", "mistral", "qwen2")  # validated beyond the Qwen3 layout (tests/test_lab_headmath.py)


def _head_math(fam, hf, layers, mixers) -> bool:
    """Decoder layers whose attention the head-internal ops recompute exactly: separate q/k/v/o projections without an output
    gate, and either the Qwen3 layout (per-head q_norm / k_norm, no softcap, plain pre-norm residual) or a validated model
    type (Llama: no q/k norms; Gemma-2: softcap, query_pre_attn_scalar, sliding layers, sandwich norms)."""
    if fam != "hf_softmax":
        return False
    c = hf.config
    H = c.num_attention_heads
    hd = getattr(c, "head_dim", None) or c.hidden_size // H
    if not all(all(hasattr(m, p) for p in ("q_proj", "k_proj", "v_proj", "o_proj")) and m.q_proj.out_features == H * hd
               for m in mixers):
        return False
    if c.model_type in HEAD_MATH_TYPES:
        return not any(hasattr(m, "q_norm") or hasattr(m, "k_norm") for m in mixers)
    return (all(hasattr(m, "q_norm") and hasattr(m, "k_norm") and m.q_norm.weight.numel() == hd and m.k_norm.weight.numel() == hd
                for m in mixers)
            and not hasattr(layers[0], "post_feedforward_layernorm") and not getattr(c, "attn_logit_softcapping", None))


def describe(hf, tok=None, nn=None) -> SimpleNamespace:
    """Names, shapes and flags of a loaded model (see the module docstring). `nn`: its nnsight view (`wrap`); HF families
    are described through nnterp's standard module names, fla families through `_paths`."""
    c, mt = hf.config, hf.config.model_type
    nn = nn if nn is not None else wrap(hf, tok)
    if type(hf).__module__.startswith("fla."):
        fam = FLA_TYPES.get(mt, "fla_delta")
        base, final = hf.model, hf.model.norm
        embed = hf.get_input_embeddings()
        layers = base.layers
        paths = [_paths(lay, fam) for lay in layers]
    else:
        layers = nn.layers._module  # the decoder layers (nnterp's `layers`, whatever the family calls them)
        base = next(m for m in hf.modules() if any(ch is layers for ch in m.children()))  # inner model whose forward the lab calls
        embed, final = nn.embed_tokens._module, nn.norm._module
        paths = [_nn_paths(nn, l, lay) for l, lay in enumerate(layers)]
        ks = [p["kind"] for p in paths]
        if all(k == "ssd" for k in ks):
            fam = "hf_mamba2"
        elif ks[0] == "delta":
            fam = "hf_linear"
        elif ks[0] == "softmax":
            fam = "hf_softmax"
        else:
            raise ValueError(f"layer kinds {sorted(set(ks))}: no lab adapter for this mix of mixers")
    kinds = [p["kind"] for p in paths]
    mixers = [_get(lay, p["mixer"]) for lay, p in zip(layers, paths)]

    layers_idx = {id(m): l for l, m in enumerate(mixers)}

    def geom(mix, kind):
        """(heads, head size, KV heads) of one layer: the head axis of its o_proj input (KV: k / v heads of a softmax layer)."""
        if kind == "softmax" and fam.startswith("fla"):
            return mix.num_heads, mix.head_dim, mix.num_kv_heads
        if kind == "softmax":  # HF softmax layers (hf_softmax; the softmax layers of an HF hybrid): nnterp's own head geometry
            e = nn.layers[layers_idx[id(mix)]].self_attn
            return e.num_heads, e.head_dim, e.num_kv_heads
        if fam == "hf_linear":
            return c.linear_num_value_heads, c.linear_value_head_dim, c.linear_num_value_heads
        if fam == "hf_mamba2":
            return c.num_heads, c.head_dim, c.num_heads
        H = getattr(mix, "num_v_heads", None) or mix.num_heads
        return H, mix.o_proj.in_features // H, H  # k / v are per head: there are no shared KV heads
    g = [geom(m, k) for m, k in zip(mixers, kinds)]
    heads, kvs = [(H, hd) for H, hd, _ in g], [kv for *_, kv in g]
    hybrid = len(set(kinds)) > 1
    H, hd, KV = max(x[0] for x in g), g[0][1], g[0][2]  # uniform models: every layer's; hybrids: H = the largest head count
    el = next(hf.parameters()).element_size()

    def row_cache_bytes(T):
        """Bytes of one prefix-cache row of T tokens: attention layers grow with T, recurrent layers do not."""
        return sum(2 * kvs[l] * heads[l][1] * T * el if k == "softmax" else max(el, 4) * _state_elems(fam, mixers[l], c, *heads[l])
                   for l, k in enumerate(kinds))
    why = {"hf_mamba2": "HF Mamba2 keeps cache_params / cache_position, not past_key_values",
           "fla_softmax": "the fla transformer under kvmask.attend assumes Tq == Tk (a suffix query against a cached prefix would be wrong)",
           "fla_gla": "GLA's cache path is untested in the lab"}
    soft = [l for l, k in enumerate(kinds) if k == "softmax"]
    sep_qkv = bool(soft) and all(all(hasattr(mixers[l], p) for p in ("q_proj", "k_proj", "v_proj", "o_proj")) for l in soft)
    flags = SimpleNamespace(
        rope_positions=fam == "hf_softmax" and hasattr(base, "rotary_emb"),  # position_ids reach RoPE (ctx_positions); fla builds RoPE from the cache offset; GPT-2-style learned positions: no
        hf_attention=fam == "hf_softmax" and all(hasattr(mixers[l], "num_key_value_groups") for l in soft),  # HF attention interface (grouped KV) + Qwen-style q/k norms: pattern / QK / composition ops
        separate_qkv=sep_qkv,  # q / k / v / o are separate Linears (not a fused qkv projection): per-head q / k / v receivers, weight-space OV views
        input_norm=all(n is not None for n in (_get(lay, p["ln_attn"]) for lay, p in zip(layers, paths))),  # a norm sits in front of every mixer (OLMo-2: only after it)
        token_embed_input=not hasattr(base, "wpe") and not hasattr(base, "embed_positions"),  # the stream starts from the token embedding alone (GPT-2 / OPT add learned positions)
        # ops that re-implement the attention block by hand (headmath.py: composition, head_qk, qk_attrib, head_sources, das):
        # validated on Qwen3 (per-head q/k norms), Llama (none) and Gemma-2 (softcap, query_pre_attn_scalar, sliding layers,
        # sandwich norms); any other layout is refused
        head_math=_head_math(fam, hf, layers, mixers),
        prefix_cache=fam in ("hf_softmax", "hf_linear", "fla_delta", "fla_rwkv7") and not hybrid,  # FLACache / DynamicCache keep state + conv windows; hybrids: kvmask assumes Tq == Tk
        vfirst=fam == "fla_rwkv7",  # the resid site carries RWKV-7's v_first stream
        chat=bool(getattr(tok, "chat_template", None)),
        uniform_heads=not hybrid,
        drop_mask=fam.startswith("fla") or fam == "hf_mamba2",  # any attention_mask makes fla go varlen
        generate=fam != "hf_mamba2",
        backend=fam == "hf_softmax",  # edit_ivs (delta ivs), LoRA export
        edges=fam == "hf_softmax" and sep_qkv and all(n is not None for n in (_get(lay, p["ln_attn"]) for lay, p in zip(layers, paths))))  # per-head q/k/v receivers
    return SimpleNamespace(
        family=fam, base=base, embed=embed, final_norm=final, layers=layers, paths=paths, kind=kinds,
        mixer=mixers, oproj=[_get(lay, p["oproj"]) for lay, p in zip(layers, paths)],
        mlp=[_get(lay, p["mlp"]) for lay, p in zip(layers, paths)], ln_attn=[_get(lay, p["ln_attn"]) for lay, p in zip(layers, paths)],
        ln_mlp=[_get(lay, p["ln_mlp"]) for lay, p in zip(layers, paths)],
        H=H, hd=hd, KV=KV, heads=heads, kv=kvs, hybrid=hybrid, L=len(layers), d=c.hidden_size, flags=flags, row_cache_bytes=row_cache_bytes,
        reuse_reason=why.get(fam) or ("a hybrid's softmax layers run kvmask.attend, which assumes Tq == Tk" if hybrid else None),
        get=lambda l, key: _get(layers[l], paths[l][key]))  # live lookup: PEFT and the like replace modules in place


GRAD_KERNEL = {  # what runs under autograd (atp / attrib), reported by atp as "kernel"
    "hf_linear": "torch reference delta rule", "hf_mamba2": "torch reference scan", "fla_softmax": "kvmask.attend (explicit fp32 softmax)",
    "fla_delta": "GDN: torch reference delta rule (transformers' chunked fp32 rule; fla's chunk backward exceeds A100 shared "
                 "memory at head_dim 256), DeltaNet: fla fused_recurrent",
    "fla_rwkv7": "fla chunk_rwkv7 (the exact fused-recurrent swap of xarch.exact_kernels has no backward)"}


@contextlib.contextmanager
def grad_kernels(a):
    """The kernels that run under autograd, for the duration of a gradient computation. fla Gated DeltaNet: the layer's
    chunk kernel (installed by _fla_post, beneath the lab dispatcher) runs the exact torch reference delta rule
    (gdn.reference_under_grad). RWKV-7: put fla's own chunk_rwkv7 back (gradients flow through it; the estimate is
    first-order anyway)."""
    if a.family == "fla_delta":
        from .recurrent import gdn

        with gdn.reference_under_grad():
            yield
        return
    mod = sys.modules.get("fla.layers.rwkv7") if a.family == "fla_rwkv7" else None
    cur = getattr(mod, "chunk_rwkv7", None)
    if not getattr(cur, "_exact", False):
        yield
        return
    from fla.ops.rwkv7 import chunk_rwkv7

    mod.chunk_rwkv7 = chunk_rwkv7
    try:
        yield
    finally:
        mod.chunk_rwkv7 = cur


# ---------------------------------------------------------------------------------------------------- refusals
REASON = {  # flag -> why an op cannot run on a family where the flag is False
    "rope_positions": "there are no RoPE position ids to remap",
    "hf_attention": "it needs the HF attention interface (attention probabilities, q/k scores) of a softmax layer",
    "softmax": "the layer is not softmax attention (no pattern, no per-head q/k/v scores)",
    "head_math": "it re-implements the attention block by hand (q/k norms, score scale, logit softcap, sliding window, "
                 "sandwich norms) and is only validated for Qwen3, Llama, Gemma-2, Mistral and Qwen2 decoder layers (support matrix: "
                 "docs/support_matrix.md)",
    "edges": "edges need per-head q/k/v receivers, which only softmax layers have",
    "backend": "this export / edit-as-intervention path is written for HF softmax decoder layers",
    "chat": "the tokenizer has no chat template",
    "generate": "its cache API is not past_key_values",
    "separate_qkv": "its attention has a fused qkv projection (or no q / k / v Linears), and this view addresses each projection on its own",
    "input_norm": "it has no norm in front of the attention (the norm sits after it), and this view reads the normed attention input",
    "token_embed_input": "the residual stream starts from the token embedding plus learned position embeddings, which the decomposition does not count",
    "mlp": "the layer has no MLP",
    "gated_mlp": "the MLP has no gate/up/down projections",
    "kernel": "only delta-rule / DPLR layers have a recurrence kernel with q / k / v / beta / o arguments",
}
ALT = {  # op -> alternative
    "attn": "head_sweep / dla (per-head output effects)",
    "head_part_patch": "head_sweep (whole-head patch)",
    "head_sources": "dla and head_sweep (per-head output)",
    "head_ov": "dla (per-head direct effect)", "head_qk": "dla and head_sweep", "qk_attrib": "dla and head_sweep",
    "composition": "path_patch with MLP / logits receivers",
    "ctx_positions": "ctx_add with the edited text", "ctx_positions_show": "ctx_add with the edited text",
    "das": "probe_train / dir_diffmeans with patch_sweep (residual-level)",
    "atp site=edge / method=ig": "atp site=head and path_patch with MLP / logits receivers",
    "edit_export_lora": "edit_export (full weights)",
    "edit_ivs": "the engine's own run / head_sweep",
    "generate": "run (metric and top tokens at the decision position)", "neuron": "dla (per-layer MLP effects)",
    "mlp site": "the attn or resid site",
    "kernel": "head_sweep / patch_sweep", "kernel_sweep": "head_sweep / patch_sweep",
}


def refusal(a, op: str, flag: str, layer: int | None = None, alt: str | None = None) -> str:
    """'<op> is not available for <family> layer <l> (<kind>): <reason>. Use <alternative>.'"""
    where = f" layer {layer} ({a.kind[layer]})" if layer is not None else " models"
    return f"{op} is not available for {a.family}{where}: {REASON[flag]}. Use {alt or ALT.get(op, 'head_sweep / patch_sweep / dla')}."
