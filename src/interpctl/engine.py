"""Interactive interpretability engine: one loaded model, named contexts with token spans, a direction
registry, and operations an agent calls one at a time (see OPS / `interpctl help`).

Conventions
- Residual at layer l = output of decoder layer l (pre final norm), as in the rest of the package.
- Positions ("pos") are given in context coordinates: an int, a list of ints, "decision" (last context
  token), "all" (every context token), a span name ("obs", "self", ...), or {"span": name, "offset": k}
  (k-th token of the span; negative counts from the end).
- A metric scores a context. Three kinds:
  * readout: {"suffix", "a", "b"} -> logp(a | ctx + suffix) - logp(b | ctx + suffix), teacher-forced (multi-token
    allowed). The suffix tokens attend to the whole context, so they can bypass the decision position.
  * probe:   {"probe": <direction name>, "layer": l, "pos": spec} -> projection of the residual at (layer, pos)
    onto the unit direction (the project's probe-style readout at the decision position).
  * head statistic (delta / DPLR layers; the fla transformer: share / argmax / a_q): {"stat": share | argmax | a_q | cos_q |
    contrast | ret_q | or_share | rho, "layer": l, "head": h, "entries": [spec, ...], "queried": i, "pos": spec} -> that
    statistic of head h's read at pos (default decision) over the entry groups (ops_state.head_stats), so sweeps rank
    heads / layers by e.g. the selective contrast of a named reader. Forward-only ops (sweeps, run, compare). It is
    computed from that layer's kernel arguments after the ivs: upstream edits and kernel ivs of the layer itself move
    it, a state iv in the same layer does not (the read geometry, not the state's content).
  Interventions apply at context positions only, so the suffix and the candidates are read out, never edited.
  Consequence: with a readout metric even pos="all" is not a complete patch (suffix tokens still attend to the
  unpatched context at the patched layer); use a probe metric when you need exact position accounting.
- Position specs also accept "after:<span>" (every token after the span up to the decision) and
  "before:<span>".
- Interventions ("ivs") are applied inside a forward pass; they never persist. Weight edits persist
  until `weights_reset`.
"""

from __future__ import annotations

import contextlib
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from . import arch, noise, nnrun, precision
from ._errors import LabError  # noqa: F401  (re-exported: `from .engine import LabError`)
from .noise import NoiseOps
from .ops_delta import DeltaOps
from .ops_claim import ClaimOps
from .ops_composition import CompositionOps
from .ops_dataset import DatasetOps
from .ops_diff import DiffOps
from .ops_edit import EditOps
from .ops_lmedit import LmEditOps
from .ops_lstsq import LstsqOps
from .ops_null import NullOps
from .ops_verbalize import VerbalizeOps
from .ops_lens import LensOps
from .ops_eap import EapOps
from .ops_steeropt import SteerOptOps
from .ops_erase import EraseOps
from .ops_lora import LoraOps
from .ops_paths import PathOps
from .ops_pattern import PatternOps
from .ops_position import PositionOps
from .ops_qk import QKOps
from .ops_sources import SourceOps
from .ops_state import StateOps
from .ops_subspace import SubspaceOps
from .ops_trace import TraceOps


SITES = ("resid", "attn", "mlp", "head")
# Reader-space capture sites: the activations the weights actually read (every reader sits behind a norm). Capture-only (no
# interventions): resid_norm = output of layer l's attention-input norm (what q/k/v_proj read; Gemma-2: input_layernorm),
# mlp_norm = output of the norm in front of the MLP (what gate/up_proj read; Qwen3 / Llama: post_attention_layernorm, Gemma-2:
# pre_feedforward_layernorm), final_norm = output of the final norm (what lm_head reads; one per model: `layer` is ignored,
# stored under the last layer), mlp_hidden = input of down_proj (act(gate) * up, width = intermediate size).
READER_SITES = ("resid_norm", "mlp_norm", "final_norm", "mlp_hidden")
MOCK_GEMMA2 = "mock-tiny-gemma2"
MOCK_DYCK = "mock-dyck"  # tiny 2-layer Qwen3 on a 7-word vocabulary (bracket balance, weights written by hand)
MOCK_SORT = "mock-sort"  # tiny 2-layer Qwen3 on a 19-word vocabulary (sorting with ties, weights written by hand)
MOCK_INDUCTION = "mock-induction"  # tiny 2-layer Qwen3 on a 19-word vocabulary (weights are written by hand)
MOCK_HARDLM = "mock-hardlm"  # tiny 2-layer Qwen3, MLP width 64, on a 75-word vocabulary "0".."74" (hidden mini-language)


def _r(x, nd=4):
    """Round floats (recursively) for compact JSON."""
    if isinstance(x, float):
        return round(x, nd)
    if isinstance(x, dict):
        return {k: _r(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_r(v, nd) for v in x]
    return x


class _ActCache(dict):
    """The activation cache; `gen` counts clear() calls, which every weight change makes (noise-floor cache key)."""
    gen = 0

    def clear(self):
        self.gen += 1
        super().clear()


class Engine(NoiseOps, PatternOps, SourceOps, PathOps, CompositionOps, SubspaceOps, TraceOps, EditOps, QKOps, ClaimOps, PositionOps, LoraOps, DatasetOps, DeltaOps, LmEditOps,
             LstsqOps, VerbalizeOps, LensOps, EapOps, SteerOptOps, EraseOps, StateOps, DiffOps, NullOps):
    def __init__(self, model: str, device: str | None = None, dtype: str | None = None, workdir: str = "interpctl_runs",
                 tf32: bool = False):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from ._util import pick_device

        self.device = pick_device(device)
        self.model_name = model
        from ._util import MOCK_MODEL, MOCK_TOKENIZER

        self.precision = precision.choose_dtype(model, self.device, dtype)  # explicit > cpu fp32 > fp32 if it fits > bf16 (precision.py)
        dtype = self.precision["dtype"]
        if self.precision.get("warning"):
            precision.warn(f"{self.precision['reason']}; running {dtype}. {self.precision['warning']}")
        td = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[dtype]
        if model == MOCK_GEMMA2:  # random tiny Gemma2 for tests: sandwich norms, attention and final logit softcaps
            from transformers import Gemma2Config, Gemma2ForCausalLM

            self.tok = AutoTokenizer.from_pretrained(MOCK_TOKENIZER)
            torch.manual_seed(0)
            cfg = Gemma2Config(vocab_size=len(self.tok), hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                               num_attention_heads=4, num_key_value_heads=2, head_dim=16, query_pre_attn_scalar=16,
                               final_logit_softcapping=3.0, attn_logit_softcapping=50.0, sliding_window=4096,
                               pad_token_id=self.tok.pad_token_id, attn_implementation="eager")
            self.hf = Gemma2ForCausalLM(cfg).to(td).to(self.device).eval()
        elif model == MOCK_INDUCTION:  # small vocab so a whole weight set is writable by hand; words <pad> <unk> <bos> t0..t15
            from tokenizers import Tokenizer, models, pre_tokenizers
            from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

            vocab = {w: i for i, w in enumerate(["<pad>", "<unk>", "<bos>"] + [f"t{i}" for i in range(16)])}
            tk = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
            tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
            self.tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", unk_token="<unk>")
            torch.manual_seed(0)
            cfg = Qwen3Config(vocab_size=len(vocab), hidden_size=64, intermediate_size=8, num_hidden_layers=2, num_attention_heads=2,
                              num_key_value_heads=2, head_dim=32, rope_theta=1e6, tie_word_embeddings=False,
                              max_position_embeddings=64, pad_token_id=0, attn_implementation="sdpa")
            self.hf = Qwen3ForCausalLM(cfg).to(td).to(self.device).eval()
        elif model == MOCK_DYCK:  # words <pad> <unk> <bos> ( ) yes no; same architecture family as mock-induction, MLP width 8
            from tokenizers import Tokenizer, models, pre_tokenizers
            from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

            vocab = {w: i for i, w in enumerate(["<pad>", "<unk>", "<bos>", "(", ")", "yes", "no"])}
            tk = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
            tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
            self.tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", unk_token="<unk>")
            torch.manual_seed(0)
            cfg = Qwen3Config(vocab_size=len(vocab), hidden_size=64, intermediate_size=8, num_hidden_layers=2, num_attention_heads=2,
                              num_key_value_heads=2, head_dim=32, rope_theta=1e6, tie_word_embeddings=False,
                              max_position_embeddings=64, pad_token_id=0, attn_implementation="sdpa")
            self.hf = Qwen3ForCausalLM(cfg).to(td).to(self.device).eval()
        elif model == MOCK_SORT:  # words <pad> <unk> <bos> <sep> <eos> t0..t13; 2 layers, d=64, 2 heads of 32, MLP width 16
            from tokenizers import Tokenizer, models, pre_tokenizers
            from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

            vocab = {w: i for i, w in enumerate(["<pad>", "<unk>", "<bos>", "<sep>", "<eos>"] + [f"t{i}" for i in range(14)])}
            tk = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
            tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
            self.tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", unk_token="<unk>")
            torch.manual_seed(0)
            cfg = Qwen3Config(vocab_size=len(vocab), hidden_size=64, intermediate_size=16, num_hidden_layers=2, num_attention_heads=2,
                              num_key_value_heads=2, head_dim=32, rope_theta=1e6, tie_word_embeddings=False,
                              max_position_embeddings=64, pad_token_id=0, attn_implementation="sdpa")
            self.hf = Qwen3ForCausalLM(cfg).to(td).to(self.device).eval()
        elif model == MOCK_HARDLM:  # words "0".."74" (0 = <bos>, also used as pad/unk); 2 layers, d=64, 2 heads of 32, MLP width 64
            from tokenizers import Tokenizer, models, pre_tokenizers
            from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

            vocab = {str(i): i for i in range(75)}
            tk = Tokenizer(models.WordLevel(vocab, unk_token="0"))
            tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
            self.tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="0", unk_token="0")
            torch.manual_seed(0)
            cfg = Qwen3Config(vocab_size=len(vocab), hidden_size=64, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                              num_key_value_heads=2, head_dim=32, rope_theta=1e6, tie_word_embeddings=False,
                              max_position_embeddings=72, pad_token_id=0, attn_implementation="sdpa")
            self.hf = Qwen3ForCausalLM(cfg).to(td).to(self.device).eval()
        elif model == MOCK_MODEL:  # random tiny Qwen3 for tests (same config as model.load_model)
            from transformers import Qwen3Config, Qwen3ForCausalLM

            self.tok = AutoTokenizer.from_pretrained(MOCK_TOKENIZER)
            torch.manual_seed(0)
            cfg = Qwen3Config(vocab_size=len(self.tok), hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                              num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=32768,
                              attn_implementation="sdpa")
            self.hf = Qwen3ForCausalLM(cfg).to(td).to(self.device).eval()
        elif model in arch.MOCKS:  # random tiny linear-recurrent models (arch.py): HF Qwen3-Next / Mamba2, fla families
            self.tok = AutoTokenizer.from_pretrained(MOCK_TOKENIZER)
            torch.manual_seed(0)
            self.hf = arch.mock(model, len(self.tok), self.tok.pad_token_id).to(td).to(self.device).eval()
        elif (loaded := arch.load(model, td)) is not None:  # fla families, HF Mamba2
            self.tok, self.hf = loaded
            self.hf = self.hf.to(self.device).eval()
        else:
            self.tok = AutoTokenizer.from_pretrained(model)
            # sdpa by default (fast, no [H, T, T] tensors); eager only inside op_attn, which needs attention weights.
            # Models without sdpa support (Gemma 2: attention logit softcap) load with eager attention throughout.
            try:
                self.hf = AutoModelForCausalLM.from_pretrained(model, dtype=td, attn_implementation="sdpa")
            except ValueError:
                self.hf = AutoModelForCausalLM.from_pretrained(model, dtype=td, attn_implementation="eager")
            self.hf = self.hf.to(self.device).eval()
        self.attn_impl = self.hf.config._attn_implementation  # the model's normal attention (ops may swap it briefly)
        self.dtype = dtype
        # TF32 runs fp32 matmuls on tensor cores (~8x on A100) with a 10-bit mantissa; off unless asked for
        self.tf32 = bool(tf32) and self.device == "cuda"
        if self.device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = self.tf32
        self.kv_budget = 8e9  # bytes of copied prefix KV cache per suffix batch (_eval_metric prefix reuse)
        self.prefix_reuse = True
        self.hf.requires_grad_(False)
        self.nn = arch.wrap(self.hf, self.tok, self.device)  # the nnsight / nnterp view of self.hf (same module, no hooks)
        self.arch = arch.describe(self.hf, self.tok, self.nn)
        if self.arch.hybrid and self.arch.family not in ("hf_linear", "fla_delta"):  # Qwen3.5 / the m-a-p GDN hybrids (arch.py)
            raise LabError(f"{self.arch.family} model with layers of kinds {sorted(set(self.arch.kind))}: only HF Qwen3.5-style and fla "
                           f"Gated DeltaNet hybrids are supported")
        self.base, self.layers = self.arch.base, self.arch.layers  # inner model whose forward the lab calls; decoder layers
        if self.arch.family != "hf_softmax":  # plain forwards build no cache (pure-linear HF models cannot size a fresh one); ops that need one ask
            self.hf.config.use_cache = False
        self.L, self.H, self.d, self.hd = self.arch.L, self.arch.H, self.arch.d, self.arch.hd
        self._install_position_hook()  # contexts may carry custom RoPE position_ids (ops_position.py)
        self._install_kernels()  # per-row kernel dispatcher of delta / DPLR layers (ops_state.py)
        self.W_U = self.hf.lm_head.weight  # [V, d]
        nnrun.exec_order(self)  # the order the model runs its modules (nnsight reads and writes are issued in it)
        self.ctx: dict[str, dict] = {}
        self.dirs: dict[str, dict] = {}
        self.cache: dict[tuple, torch.Tensor] = _ActCache()  # (ctx, site, layer) -> [T, d] or [T, H, hd] (cpu, model dtype)
        # host-RAM cap on self.cache; least recently used contexts are dropped first (<= 0: no cap)
        self.cache_bytes = float(os.environ.get("LAB_CACHE_GB", 16)) * 1e9
        self.orig_weights: dict[str, torch.Tensor] = {}
        self.workdir = Path(workdir)
        (self.workdir / "arrays").mkdir(parents=True, exist_ok=True)
        self.journal_path = self.workdir / "journal.jsonl"
        self.n_forward = 0
        self.role = "admin"  # set per request by the server when role tokens are configured (server.serve roles=)
        import gc
        gc.freeze()  # the imported libraries and the model are long-lived: call()'s gc.collect() need not walk them (nnsight / nnterp add many objects)

    # ------------------------------------------------------------------ helpers
    def _nh(self, l):
        """Heads of layer l (hybrids: the softmax and linear layers differ; self.H is the largest count)."""
        return self.arch.heads[l][0]

    def _hd(self, l):
        """Head size of layer l (the o_proj input is [heads, head size])."""
        return self.arch.heads[l][1]

    def _q_gated(self, l):
        """Softmax layer whose q_proj also emits a per-head output gate, rows [q_h | gate_h] per head (Qwen3.5, Qwen3-Next)."""
        q = getattr(self._mix(l), "q_proj", None)
        return q is not None and q.out_features == 2 * self._nh(l) * self._hd(l)

    def _head_units(self, Ls):
        """(layer, head) for every head of the layers Ls (each layer its own head count)."""
        return [(l, h) for l in Ls for h in range(self._nh(l))]

    def _head_grid(self, Ls, units, vals):
        """values per (layer, head) unit -> [len(Ls), self.H] (NaN where a layer has fewer heads: hybrids)."""
        arr = np.full((len(Ls), self.H), np.nan)
        for (l, h), v in zip(units, vals):
            arr[Ls.index(l), h] = v
        return arr

    def _mix(self, l):
        """Token mixer of layer l (hf_softmax: self_attn; see arch.describe for the other families)."""
        return self.arch.get(l, "mixer")

    def _oproj(self, l):
        """Output projection of layer l's mixer: its input is the per-head output (the 'head' site)."""
        return self.arch.get(l, "oproj")

    def _mlp(self, l):
        m = self.arch.get(l, "mlp")
        if m is None:
            raise LabError(arch.refusal(self.arch, "mlp site", "mlp", l))
        return m

    def _ln_attn(self, l):
        return self.arch.get(l, "ln_attn")

    def _ln_mlp(self, l):
        m = self.arch.get(l, "ln_mlp")
        if m is None:
            raise LabError(arch.refusal(self.arch, "mlp site", "mlp", l))
        return m

    def _pre_mlp_norm(self, l):
        """Norm whose output the MLP reads: post_attention_layernorm, or Gemma-2's pre_feedforward_layernorm (there
        post_attention_layernorm normalises the attention output before the residual add and the MLP sits behind its own
        pre-norm)."""
        lay = self.layers[l]
        return lay.pre_feedforward_layernorm if hasattr(lay, "pre_feedforward_layernorm") else self._ln_mlp(l)

    def _down_proj(self, l):
        mlp = self._mlp(l)
        if not hasattr(mlp, "down_proj"):
            raise LabError(f"layer {l}'s MLP ({type(mlp).__name__}) has no down_proj; the mlp_hidden site is the down_proj input of a gated MLP")
        return mlp.down_proj

    def _site_layers(self, site) -> list[int]:
        """Layers a capture of `site` is recorded under (final_norm: the one norm, filed under the last layer)."""
        return [self.L - 1] if site == "final_norm" else list(range(self.L))

    def _site_mod(self, site, l):
        """Module whose forward output (resid, attn, attnw, mlp, vfirst, and the reader sites resid_norm / mlp_norm /
        final_norm) or input (head: o_proj, mlp_hidden: down_proj) is the site."""
        if site in ("resid", "vfirst"):
            return self.layers[l]
        if site == "resid_norm":
            return self._ln_attn(l)
        if site == "mlp_norm":
            return self._pre_mlp_norm(l)
        if site == "final_norm":
            return self.arch.final_norm
        if site == "mlp_hidden":
            return self._down_proj(l)
        if site not in ("attn", "attnw", "mlp", "head"):
            raise LabError(f"unknown site {site!r}; sites: {SITES + READER_SITES}")
        return {"attn": self._mix, "attnw": self._mix, "mlp": self._mlp, "head": self._oproj}[site](l)

    def _need(self, flag: str, op: str, layer: int | None = None, alt: str | None = None):
        """Raise the LabError of spec section 2 when `op` needs a capability this family lacks. flag: an arch.flags name,
        or 'softmax' (layer kind). Chat templates are only enforced off the HF softmax path (today's behaviour there)."""
        a = self.arch
        if flag == "chat" and a.family == "hf_softmax":
            return
        ok = (a.kind[layer] == "softmax" if layer is not None else all(k == "softmax" for k in a.kind)) if flag == "softmax" \
            else getattr(a.flags, flag)
        if not ok:
            raise LabError(arch.refusal(a, op, flag, layer, alt))

    def _logits(self, h: torch.Tensor) -> torch.Tensor:
        """lm_head on final hidden states, with the model's final logit softcap (Gemma 2: cap * tanh(x / cap))."""
        x = self.hf.lm_head(h)
        cap = getattr(self.hf.config, "final_logit_softcapping", None)
        return cap * torch.tanh(x / cap) if cap else x

    def _stop_ids(self) -> set:
        """Token ids that end a generated turn: tokenizer EOS, generation_config EOS (Gemma: <end_of_turn>), <|im_end|>."""
        ids = {self.tok.eos_token_id}
        g = getattr(getattr(self.hf, "generation_config", None), "eos_token_id", None)
        ids |= set(g if isinstance(g, list) else [g])
        im = self.tok.convert_tokens_to_ids("<|im_end|>")
        if im is not None and im != self.tok.unk_token_id:
            ids.add(im)
        return ids - {None}

    def _enc(self, s: str) -> list[int]:
        return self.tok(s, add_special_tokens=False).input_ids

    def _get_ctx(self, name):
        if name not in self.ctx:
            raise LabError(f"unknown context {name!r}; have {sorted(self.ctx)}")
        return self.ctx[name]

    def _pos(self, c: dict, spec) -> list[int]:
        T = len(c["ids"])
        if spec is None or spec == "decision":
            return [T - 1]
        if spec == "all":
            return list(range(T))
        if isinstance(spec, int):
            return [spec % T]
        if isinstance(spec, list):  # ints, or any mix of specs (e.g. ["year", "price"]): the union of their positions
            return sorted({q for p in spec for q in ([int(p) % T] if isinstance(p, int) else self._pos(c, p))})
        if isinstance(spec, str) and spec.startswith(("after:", "before:")):
            kind, sp = spec.split(":", 1)
            s, e = c["spans"][sp]
            return list(range(e, T)) if kind == "after" else list(range(0, s))
        if isinstance(spec, str):
            if spec not in c["spans"]:
                raise LabError(f"unknown span {spec!r}; spans: {sorted(c['spans'])}")
            s, e = c["spans"][spec]
            return list(range(s, e))
        if isinstance(spec, dict) and "span" in spec:
            s, e = c["spans"][spec["span"]]
            k = int(spec.get("offset", 0))
            p = (e + k) if k < 0 else (s + k)
            if not s <= p < e:
                raise LabError(f"offset {k} outside span {spec['span']}")
            return [p]
        raise LabError(f"bad position spec {spec!r}")

    def _map_pos(self, dst: dict, src: dict, dpos: list[int], spec) -> list[int]:
        """Source positions for destination positions. Identity for equal lengths; end-aligned otherwise
        for 'decision'; span-aligned when spec is a span present in both."""
        if len(dst["ids"]) == len(src["ids"]):
            return dpos
        if spec in (None, "decision"):
            return [len(src["ids"]) - 1]
        if isinstance(spec, str) and spec in dst["spans"] and spec in src["spans"]:
            (ds, de), (ss, se) = dst["spans"][spec], src["spans"][spec]
            if de - ds == se - ss:
                return [ss + (p - ds) for p in dpos]
        raise LabError("source and destination differ in length; use 'decision' or an equal-length span")

    def _dir(self, spec) -> torch.Tensor:
        if torch.is_tensor(spec):
            return spec
        if isinstance(spec, str):
            if spec not in self.dirs:
                raise LabError(f"unknown direction {spec!r}; have {sorted(self.dirs)}")
            k = self.dirs[spec].get("kind", "dir")
            if k != "dir":
                raise LabError(f"direction {spec!r} is kind {k!r}, need 'dir'" + (f"; use {spec + '_delta'!r} for the class-mean direction" if k == "eraser" else ""))
            return self.dirs[spec]["vec"]
        return torch.tensor(spec, dtype=torch.float32)

    def _metric(self, c: dict, metric: dict | None) -> dict:
        m = metric or c.get("metric")
        if not m:
            raise LabError("no metric: pass metric={'suffix':..., 'a':..., 'b':...} or set one on the context")
        if isinstance(m, str):  # a name registered with metric_add
            sp = self.metrics.get(m)
            if sp is None:
                raise LabError(f"unknown metric name {m!r}; registered (metric_add): {sorted(self.metrics)}")
            if sp["kind"] == "probe":
                return {"probe": sp["probe"], "layer": sp["layer"], "pos": sp["pos"]}
            if sp["kind"] == "contrast" and len(sp["a"]) == len(sp["b"]) == 1:
                return {"suffix": sp["suffix"], "a": sp["a"][0], "b": sp["b"][0]}
            raise LabError(f"metric {m!r} ({sp['kind']}, {'several candidates' if sp['kind'] == 'contrast' else 'no readout'}) "
                           f"is only evaluated by dataset_eval / edit_eval; pass a readout or probe here")
        return m

    # ------------------------------------------------------------------ core forward with hooks
    def _pad(self, rows):
        B, T = len(rows), max(len(r) for r in rows)
        ids = torch.full((B, T), self.tok.pad_token_id or 0, dtype=torch.long)
        mask = torch.zeros((B, T), dtype=torch.long)
        for i, r in enumerate(rows):
            ids[i, : len(r)] = torch.tensor(r)
            mask[i, : len(r)] = 1
        ids, mask = ids.to(self.device), mask.to(self.device)
        self._pad_last = (ids, self._pad_positions(rows, T))  # remapped rows: the inner model gets their position_ids via a pre-hook
        return ids, mask

    def _forward(self, rows: list[list[int]], ivs_per_row: list[list[dict]], capture: dict | None = None, lp_pos=None):
        """One forward pass with interventions; capture = {site: [layers]} for site in resid | attn | mlp | head |
        attnw (attention weights) | the reader sites resid_norm | mlp_norm | final_norm | mlp_hidden (READER_SITES).
        Captures are taken after the interventions at that site.
        lp_pos: per row, positions at which to return next-token log-probs (default: the row's last token).
        Returns ([tensor [P_i, V] per row] on cpu, {site: {layer: tensor}})."""
        capture = capture or {}
        got = {k: {} for k in capture}
        with self._forward_scope(ivs_per_row):
            ids, mask = self._pad(rows)
            with self._kernel_capture(capture, got):
                hs = nnrun.forward(self, nnrun.plan(self, ivs_per_row, capture, got), input_ids=ids, attention_mask=mask)["last_hidden_state"]
            pp = lp_pos if lp_pos is not None else [[len(r) - 1] for r in rows]
            lp = [torch.log_softmax(self._logits(hs[i, p]).float(), -1).cpu() if len(p) else None for i, p in enumerate(pp)]
        return lp, got

    def _resolve_ivs(self, c: dict, ivs: list[dict] | None) -> list[dict]:
        out = []
        for iv in ivs or []:
            iv = dict(iv)
            if iv.get("kind") == "delta":  # a weight diff as an activation intervention (ops_delta.py)
                from .ops_delta import resolve_delta

                out.append(resolve_delta(self, c, iv))
                self._delta_guard(out[-1:])
                continue
            if iv.get("kind") == "kernel":  # raw kernel argument / output of a delta or DPLR layer (ops_state.py)
                out.append(self._resolve_kernel_iv(c, iv))
                continue
            if iv.get("kind") in ("state", "conv_tap"):  # state entry removal / one conv tap zeroed (ops_state.py)
                r = self._resolve_state_iv(c, iv) if iv["kind"] == "state" else self._resolve_conv_tap(c, iv)
                if r is not None:  # None: an empty entry set / head list is a no-op
                    out.append(r)
                continue
            kind, site = iv.get("kind"), iv.get("site", "resid")
            if kind == "ablate":
                kind = iv.get("mode", "zero")
            if kind == "steer":
                site = "resid"
            if site not in SITES:
                raise LabError(f"bad site {site}" + (f": {site} is a capture-only reader-space site; interventions act on {SITES}" if site in READER_SITES else ""))
            if kind == "leace":
                en = iv.get("eraser")
                e0 = self.dirs.get(en) if isinstance(en, str) else None
                if e0 is None or e0.get("kind") != "eraser":
                    raise LabError(f"mode=leace needs eraser=<name of a kind 'eraser' entry (run eraser_fit)>; got {en!r}"
                                   + (f" of kind {e0.get('kind', 'dir')!r}" if e0 else f"; have {sorted(self.dirs)}"))
                if "layer" not in iv:
                    iv["layer"] = self.dirs[en].get("layer")  # default: the layer the eraser was fit at
            l = int(iv["layer"])
            if site == "mlp":
                self._mlp(l)  # LabError when the layer has no MLP
            pos = self._pos(c, iv.get("pos", "all" if kind == "steer" else "decision"))
            r = {"kind": kind, "site": site, "layer": l, "pos_t": torch.tensor(pos), "head": iv.get("head")}
            if site == "head" and r["head"] is None:
                raise LabError("site 'head' needs head")
            if kind == "steer":
                v = self._dir_width(iv["dir"], self.d, "a steering intervention (it adds to the residual stream)")
                if iv.get("unit", True):
                    v = v / v.norm()
                r["vec"] = (float(iv.get("alpha", 1.0)) * v).to(self.device)
            elif kind == "patch":
                src = self._get_ctx(iv["src"])
                spos = self._map_pos(c, src, pos, iv.get("pos", "decision"))
                full = self._cached(iv["src"], site, int(iv.get("src_layer", l)))  # read at src_layer, write at layer
                v = full[spos] if site != "head" else full[spos][:, r["head"]]
                r["val"] = v.to(self.device)
                if site == "resid" and self.arch.flags.vfirst:  # RWKV-7: v_first travels with the residual stream
                    r["vf"] = self._cached(iv["src"], "vfirst", int(iv.get("src_layer", l)))[spos].to(self.device)
            elif kind == "subpatch":
                if site != "resid":
                    raise LabError("subpatch works on site 'resid' only")
                src = self._get_ctx(iv["src"])
                spos = self._map_pos(c, src, pos, iv.get("pos", "decision"))
                ds = [iv["dirs"]] if isinstance(iv["dirs"], str) else list(iv["dirs"])
                M = torch.stack([(x if torch.is_tensor(x) else self._dir(x)).float().cpu() for x in ds], 1)
                U, S, _ = torch.linalg.svd(M, full_matrices=False)  # orthonormalise; drops linearly dependent directions
                r["Q"] = U[:, S > 1e-5 * S.max()].to(self.device)
                r["val"] = self._cached(iv["src"], site, l)[spos].to(self.device)
            elif kind == "mean":
                names = iv.get("over") or [iv.get("src") or c["name"]]
                vals = [self._cached(n, site, l) for n in names]
                v = torch.cat([x if site != "head" else x[:, r["head"]] for x in vals]).mean(0)
                r["val"] = v.to(self.device)
            elif kind == "scale":
                r["factor"] = float(iv.get("factor", 0.0))
            elif kind == "leace":
                e = self.dirs.get(iv.get("eraser"))
                if e is None or e.get("kind") != "eraser":
                    raise LabError(f"mode=leace needs eraser=<name of a kind 'eraser' entry (run eraser_fit)>; got {iv.get('eraser')!r}"
                                   + (f" of kind {e.get('kind', 'dir')!r}" if e else f"; have {sorted(self.dirs)}"))
                if site != "resid":
                    raise LabError("mode=leace works on site 'resid' only")
                if l != e.get("layer"):
                    raise LabError(f"eraser {iv['eraser']!r} was fit at layer {e.get('layer')}, cannot apply at layer {l}")
                r["eraser"] = {k: e[k] for k in ("mean", "L", "R")}
            elif kind != "zero":
                raise LabError(f"unknown intervention kind {kind}")
            out.append(r)
        return out

    def _cached(self, name: str, site: str, l: int) -> torch.Tensor:
        """Activation of ctx `name` at (site, layer), from one all-layer forward kept in self.cache. The cache is LRU by
        context under self.cache_bytes; an entry is a pure function of (ids, site, layer, weights), so eviction only
        costs a recompute (weight edits clear the cache)."""
        if site == "final_norm":
            l = self.L - 1  # the final norm is one module: `layer` is ignored
        key = (name, site, l)
        if key in self.cache:
            if next(reversed(self.cache))[0] != name:  # mark the context recently used (dict keeps insertion order)
                for k in [k for k in self.cache if k[0] == name]:
                    self.cache[k] = self.cache.pop(k)
        else:
            c = self._get_ctx(name)
            _, got = self._forward([c["ids"]], [[]], capture={site: self._site_layers(site)}, lp_pos=[[]])
            for ll, t in got[site].items():
                self.cache[(name, site, ll)] = t[0, : len(c["ids"])].to(torch.float32 if site in ("k:g", "k:w", "k:dt") else self.hf.dtype)  # model dtype: lossless (decay logs are fp32)
            self._evict_cache(keep=name)
            if key not in self.cache:
                raise LabError(f"site {site!r} was not recorded at layer {l}: the module it reads is never called on this architecture")
        return self.cache[key].float()

    def _cache_nbytes(self):
        return sum(t.numel() * t.element_size() for t in self.cache.values())

    def _evict_cache(self, keep):
        """Drop least recently used contexts until the cache fits self.cache_bytes (never the context `keep`)."""
        if self.cache_bytes <= 0:
            return
        while self._cache_nbytes() > self.cache_bytes:
            old = next((k[0] for k in self.cache if k[0] != keep), None)
            if old is None:
                return
            self._drop_cache(old)

    def _metric_rows(self, c, m):
        if "stat" in m or "logprobs" in m:
            raise LabError(f"a {'head-statistic' if 'stat' in m else 'log-prob'} metric ({'stat' if 'stat' in m else 'logprobs'}=...) "
                           "is read by forward-only sweeps / run / compare (_eval_metric); this op needs a readout metric "
                           "(suffix / a / b) or a probe")
        base = list(c["ids"]) + self._enc(m.get("suffix", ""))
        rows, spans = [], []
        for cand in (m["a"], m["b"]):
            t = self._enc(cand)
            rows.append(base + t)
            spans.append((len(base), len(base) + len(t), t))
        return rows, spans

    def _readout_plan(self, c, m):
        """Rows to run and what to read for a readout metric: (rows, lp_pos per row, reads [(row, pos, tok, sign)]).
        When both candidates are single tokens, both are read at the last position of one shared row (context +
        suffix), so one row replaces two; otherwise one teacher-forced row per candidate."""
        rows, spans = self._metric_rows(c, m)
        (s, _e, ta), (_s2, _e2, tb) = spans
        if len(ta) == 1 and len(tb) == 1:
            return [rows[0][:s]], [[s - 1]], [(0, 0, ta[0], 1), (0, 0, tb[0], -1)]
        reads = [(q, i, t, 1 if q == 0 else -1) for q, (_s, _e, toks) in enumerate(spans) for i, t in enumerate(toks)]
        return rows, [list(range(ss - 1, ee - 1)) for ss, ee, _t in spans], reads

    def _plain_forward(self) -> bool:
        """True when a forward is the plain model plus _with_ivs hooks: its normal attention and no hooks other than the
        position pre-hook. Ops that install their own hooks or attention function (path_patch, head_part_patch, ...)
        make this False, and _eval_metric then runs whole rows."""
        if self.hf.config._attn_implementation != self.attn_impl or self.__dict__.get("_ambient"):  # (_ambient: reads / writes an op keeps over every forward)
            return False
        from torch.nn.modules import module as tm

        if tm._global_forward_hooks or tm._global_forward_pre_hooks:
            return False
        for mod in self.hf.modules():  # the engine's own hooks (dispatcher layer tracking: _own_hooks) do not count
            pre = [i for i in mod._forward_pre_hooks if i not in self._own_hooks]
            if mod._forward_hooks or pre:
                if not (mod is self.base and len(pre) == 1 and not mod._forward_hooks):
                    return False
        return True

    def _reuse_start(self, rows, lp_pos, iv_sets) -> int:
        """First position that has to be recomputed when every intervention sits at or after it (0 = no reuse). The
        tokens before it are identical in every row and untouched by the ivs, so their keys/values come from one clean
        prefix pass."""
        if len(iv_sets) < 2:
            return 0
        self._reuse_last = (False, "prefix_reuse is off" if not self.prefix_reuse else None)  # what sweeps report (_reuse_report)
        if not self.prefix_reuse:
            return 0
        if not self.arch.flags.prefix_cache:
            self._reuse_last = (False, self.arch.reuse_reason)
            return 0
        if not self._plain_forward():
            self._reuse_last = (False, "hooks or attention swapped by another op")
            return 0
        p0 = min(min(p) for p in lp_pos if p)
        for ivs in iv_sets:
            for iv in ivs:
                if iv["pos_t"] is None:  # a delta iv with pos 'all' acts on the prefix too
                    self._reuse_last = (False, "an intervention acts on every position")
                    return 0
                if len(iv["pos_t"]):
                    p0 = min(p0, iv.get("dep", int(iv["pos_t"].min())))  # state / conv-tap ivs read earlier tokens (ops_state.py)
        if p0 < 16 or any(list(map(int, r[:p0])) != list(map(int, rows[0][:p0])) for r in rows):
            self._reuse_last = (False, "interventions or readout before position 16, or rows differ in the prefix")
            return 0
        self._reuse_last = (True, None)
        return p0

    def _reuse_report(self) -> dict:
        """Prefix-reuse status of the latest multi-set _eval_metric, for sweep results (non-HF-softmax families only)."""
        if self.arch.family == "hf_softmax":
            return {}
        on, why = getattr(self, "_reuse_last", (False, None))
        return {"prefix_reuse": on, **({"reuse_reason": why} if why else {})}

    def _row_positions(self, rows, T):
        """[B, T] position ids for right-padded rows (remapped rows keep theirs)."""
        P = self._pad_positions(rows, T)
        return P if P is not None else torch.arange(T, device=self.device)[None].expand(len(rows), T)

    def _cache_mask(self, mask):
        """attention_mask for forwards that carry a cache. HF pure-linear models cannot size their cache for the (unused)
        full-attention mask, so they get the per-layer-type mask dict with no masking: rows are right-padded and causal."""
        return {"full_attention": None, "linear_attention": None} if self.arch.family == "hf_linear" else mask

    @staticmethod
    def _repeat_cache(kv, B):
        """kv.batch_repeat_interleave(B); HF 5.22's linear-attention cache layers lack the method, so their conv / recurrent
        states (one batch row each) are repeated here."""
        for lay in kv.layers:
            if hasattr(lay, "batch_repeat_interleave"):
                lay.batch_repeat_interleave(B)
                continue
            for i in range(lay.number_of_states):
                if lay.is_conv_states_initialized[i]:
                    lay.conv_states[i] = lay.conv_states[i].repeat_interleave(B, 0)
                if lay.is_recurrent_states_initialized[i]:
                    lay.recurrent_states[i] = lay.recurrent_states[i].repeat_interleave(B, 0)

    def _prefix_kv(self, row, p0):
        P = self._row_positions([row[:p0]], p0)
        out = self.base(input_ids=torch.tensor([list(map(int, row[:p0]))], device=self.device), position_ids=P,
                            attention_mask=self._cache_mask(torch.ones((1, p0), dtype=torch.long, device=self.device)), use_cache=True)
        self.n_forward += 1
        return out.past_key_values

    def _suffix_forward(self, pkv, p0, rows, ivs_per_row, lp_pos):
        """_forward for rows sharing the clean prefix [0, p0) whose keys/values are in pkv: only the tails run, with
        the ivs' positions shifted by -p0. Same result as _forward up to float reassociation."""
        import copy

        T = max(len(r) for r in rows)
        B = len(rows)
        ids = torch.full((B, T - p0), self.tok.pad_token_id or 0, dtype=torch.long)
        mask = torch.zeros((B, T), dtype=torch.long)
        mask[:, :p0] = 1
        for i, r in enumerate(rows):
            ids[i, : len(r) - p0] = torch.tensor(list(map(int, r[p0:])))
            mask[i, p0: len(r)] = 1
        P = self._row_positions(rows, T)[:, p0:]
        shifted = [[self._shift_iv(iv, p0) for iv in ivs] for ivs in ivs_per_row]
        kv = copy.deepcopy(pkv)
        self._repeat_cache(kv, B)
        with self._forward_scope(shifted):
            hs = nnrun.forward(self, nnrun.plan(self, shifted), input_ids=ids.to(self.device), attention_mask=self._cache_mask(mask.to(self.device)),
                               position_ids=P, past_key_values=kv, use_cache=True)["last_hidden_state"]
            return [torch.log_softmax(self._logits(hs[i, [q - p0 for q in pp]]).float(), -1).cpu() for i, pp in enumerate(lp_pos)]

    def _eval_metric(self, c, m, iv_sets: list[list[dict]], batch: int = 8):
        """Metric value for each intervention set (list of resolved ivs). Also records (context, metric, edited?) of the running
        call for its noise floor (noise.py). See _eval_metric_raw."""
        vals = self._eval_metric_raw(c, m, iv_sets, batch)
        self._nf_note(c, m, iv_sets, vals)
        return vals

    def _eval_metric_raw(self, c, m, iv_sets: list[list[dict]], batch: int = 8):
        """Metric value for each intervention set (list of resolved ivs). Readouts with single-token candidates run one
        row per set (two otherwise). With several sets whose ivs all sit at or after position p0 (e.g. head patches at
        the decision token), the clean prefix [0, p0) runs once and only the tails run per set (_reuse_start)."""
        self._reuse_last = (False, None)
        if "stat" in m:  # head statistic of one head's read (ops_state._eval_head_stat)
            return self._eval_head_stat(c, m, iv_sets, batch)
        if "logprobs" in m:  # K-way log-probs at one position: the margin of the target
            return [self._lp_margin(m, x) for x in self._eval_logprobs(c, m, iv_sets, batch)]
        if "probe" in m:
            v = self._dir_width(m["probe"], self.d, "a probe metric (it reads the residual stream)")
            v = v / v.norm()
            l, ppos = int(m["layer"]), self._pos(c, m.get("pos", "decision"))
            vals = []
            for k in range(0, len(iv_sets), batch):
                chunk = iv_sets[k: k + batch]
                _, got = self._forward([c["ids"]] * len(chunk), chunk, capture={"resid": [l]}, lp_pos=[[]] * len(chunk))
                vals += [float(got["resid"][l][j, ppos].mean(0) @ v) for j in range(len(chunk))]
            return vals
        rows0, pos0, reads = self._readout_plan(c, m)
        nr = len(rows0)
        p0 = self._reuse_start(rows0, pos0, iv_sets)
        if p0:
            pkv = self._prefix_kv(rows0[0], p0)
            fit = int(self.kv_budget // (self.arch.row_cache_bytes(max(len(r) for r in rows0)) * nr))
            per = max(1, min(64 // nr, fit))
        else:
            per = max(1, batch // nr)
        vals = []
        for k in range(0, len(iv_sets), per):
            chunk = iv_sets[k: k + per]
            rows = [r for _ in chunk for r in rows0]
            ivr = [ivs for ivs in chunk for _ in rows0]
            pos = [p for _ in chunk for p in pos0]
            lp = self._suffix_forward(pkv, p0, rows, ivr, pos) if p0 else self._forward(rows, ivr, lp_pos=pos)[0]
            for j in range(len(chunk)):
                vals.append(float(sum(sg * lp[nr * j + q][i, t] for q, i, t, sg in reads)))
        return vals

    def _lp_tokens(self, m):
        toks = m["logprobs"]
        if not isinstance(toks, list) or len(toks) < 2:
            raise LabError("metric logprobs needs a list of >= 2 candidate tokens (token ids or single-token strings)")
        ids = []
        for t in toks:
            if isinstance(t, str):
                e = self._enc(t)
                if len(e) != 1:
                    raise LabError(f"logprobs candidate {t!r} is {len(e)} tokens; give single-token strings or token ids")
                t = e[0]
            if not isinstance(t, int) or not 0 <= t < self.hf.config.vocab_size:
                raise LabError(f"logprobs candidate {t!r} is not a token id")
            ids.append(int(t))
        tg = m.get("target", 0)
        if not isinstance(tg, int) or not 0 <= tg < len(ids):
            raise LabError(f"logprobs target must index the candidates (0..{len(ids) - 1}), got {tg!r}")
        return ids

    def _eval_logprobs(self, c, m, iv_sets, batch=8):
        """[sets, K] float64: the full-vocabulary next-token log-probs of the K candidates of a metric {'logprobs': [tokens],
        'target': i, 'pos': 'decision'} at one context position (default the last token), one row per iv set."""
        ids = self._lp_tokens(m)
        pos = self._pos(c, m.get("pos", "decision"))
        if len(pos) != 1:
            raise LabError(f"metric logprobs reads one position; pos={m.get('pos')!r} gives {len(pos)}")
        out = []
        for k in range(0, len(iv_sets), batch):
            chunk = iv_sets[k: k + batch]
            lp, _ = self._forward([c["ids"]] * len(chunk), chunk, lp_pos=[pos] * len(chunk))
            out += [x[0, ids].double().numpy() for x in lp]
        return out

    @staticmethod
    def _lp_margin(m, x):
        """The target's log-prob minus the strongest other candidate's."""
        tg = m.get("target", 0)
        return float(x[tg] - np.delete(x, tg).max())

    def _last_logprobs(self, ids, riv):
        return self._forward([ids], [riv])[0][0][-1]

    @contextlib.contextmanager
    def _ambient_prog(self, add):
        """For the duration of the block every forward the engine makes (`_forward`, `_suffix_forward`) also runs `add(prog)`'s events (nnrun.Prog:
        on_input / on_output / on_inputs): the nnsight form of hooks an op installs around calls to `_eval_metric` and friends. While one is
        in force the forward is not the plain model (`_plain_forward`)."""
        amb = self.__dict__.setdefault("_ambient", [])
        amb.append(add)
        try:
            yield
        finally:
            amb.remove(add)

    @contextlib.contextmanager
    def _forward_scope(self, ivs_per_row):
        """Around one forward (one trace): the kernel ivs (kernel / state / conv_tap) go to the dispatcher, which applies them inside
        the layers' kernel calls (ops_state.py); the site ivs are applied by nnrun inside the trace. Counts the forward."""
        kspec: dict[int, list] = {}
        for i, ivs in enumerate(ivs_per_row):
            for iv in ivs:
                if iv["kind"] in nnrun.KERNEL_KINDS:
                    kspec.setdefault(iv["layer"], []).append((i, iv))
        old_spec, self._kspec = self._kspec, kspec
        try:
            yield
            self.n_forward += 1
        finally:
            self._kspec = old_spec
            self._kover = {}  # no stale overridden q / k / v for the next forward's bonus term

    # ================================================================== OPS
    def op_info(self):
        """Model, shapes, contexts, directions, active weight edits, forward-pass count."""
        return {"model": self.model_name, "device": self.device, "dtype": self.dtype, "tf32": self.tf32, "precision": self._precision_info(), "layers": self.L, "heads": self.H, "head_dim": self.hd,
                "kv_heads": self.arch.KV, "d_model": self.d,
                **({"heads_per_layer": [list(x) for x in self.arch.heads], "kv_heads_per_layer": self.arch.kv} if self.arch.hybrid else {}),
                "family": self.arch.family, "layer_kinds": self.arch.kind, "prefix_cache": self.arch.flags.prefix_cache,
                **({"load": self.hf.lab_load_info} if hasattr(self.hf, "lab_load_info") else {}),
                "contexts": {k: {"len": len(v["ids"]), "spans": v["spans"], "metric": v.get("metric")} for k, v in self.ctx.items()},
                "directions": {k: {kk: vv for kk, vv in v.items() if kk != "vec" and not torch.is_tensor(vv)} for k, v in self.dirs.items()},
                "lenses": {k: sorted(v) for k, v in self.lenses.items()},
                "weight_edits": sorted(self.orig_weights), "n_forward": self.n_forward,
                "cache": {"entries": len(self.cache), "gb": round(self._cache_nbytes() / 1e9, 3), "cap_gb": self.cache_bytes / 1e9}}

    def op_precision(self, tf32: bool | None = None):
        """Show or set TF32 matmuls (CUDA only; serve --tf32 sets it at start). TF32 makes an fp32 model several times
        faster with a 10-bit mantissa in matmuls: every number shifts slightly, so re-run `controls` after switching and
        do not compare numbers across a switch. The `precision` object says how the dtype was chosen (chosen: "explicit" for
        --dtype, "auto" = float32 on cpu, float32 on cuda / mps when the model fits (reason: the estimate against free memory),
        else bfloat16) and whether identities are exact (float32 without TF32)."""
        if tf32 is not None:
            if self.device != "cuda":
                raise LabError("tf32 needs a CUDA device")
            self.tf32 = bool(tf32)
            torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = self.tf32
        return {"dtype": self.dtype, "tf32": self.tf32, "precision": self._precision_info()}

    def _precision_info(self) -> dict:
        """How the dtype was chosen: {"dtype", "chosen": "auto" | "explicit", "reason", "exact_identities", (auto, accelerator:
        n_params, fp32_need_gb, free_gb)}. exact_identities: float32 without TF32 (the identities the docs state hold to ~1e-5)."""
        p = {k: v for k, v in self.precision.items() if k != "warning"}
        return {**p, "dtype": self.dtype, "tf32": self.tf32, "exact_identities": self.dtype == "float32" and not self.tf32,
                "noise_floor_reported": self.dtype in noise.HALF}

    def op_ctx_add(self, name: str, text: str | None = None, chat: list | None = None, spans: dict | None = None,
                   metric: dict | None = None, ids: list | None = None):
        """Register a context from raw text or chat messages [{role, content}] (Qwen chat template, thinking
        disabled, generation prompt added). spans: {name: substring (first occurrence) | [tok_start, tok_end] |
        {"chars": [char_start, char_end]} (character range in the final text; covers every token it overlaps)}.
        ids=[token ids] registers the tokens as they are (e.g. items that carry a BOS); spans are then [tok_start, tok_end]
        and text is their decode."""
        if ids is not None:
            if text is not None or chat is not None:
                raise LabError("pass ids or text/chat, not both")
            ids = [int(t) for t in ids]
            text, offs = self.tok.decode(ids), None
        else:
            if chat is not None:
                text = self.tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            if text is None:
                raise LabError("need text, chat or ids")
            enc = self.tok(text, return_offsets_mapping=True, add_special_tokens=False)
            ids, offs = enc["input_ids"], enc["offset_mapping"]
        sp = {}
        for k, v in (spans or {}).items():
            if isinstance(v, (str, dict)):
                if offs is None:
                    raise LabError(f"span {k!r}: with ids= give spans as [tok_start, tok_end]")
                if isinstance(v, dict):
                    cs, ce = (int(x) for x in v["chars"])
                else:
                    cs = text.find(v)
                    if cs < 0:
                        raise LabError(f"span text for {k!r} not found")
                    ce = cs + len(v)
                toks = [i for i, (a, b) in enumerate(offs) if a < ce and b > cs]
                if not toks:
                    raise LabError(f"span {k!r} covers no token")
                sp[k] = [toks[0], toks[-1] + 1]
            else:
                sp[k] = [int(v[0]), int(v[1])]
        self._drop_cache(name)
        self.ctx[name] = {"name": name, "ids": list(ids), "text": text, "spans": sp, "metric": metric}
        return {"name": name, "len": len(ids), "spans": sp}

    def op_ctx_show(self, name: str, span: str | None = None, start: int | None = None, end: int | None = None,
                    text: bool = False, pad: int = 0):
        """Tokens with indices (a span with `pad` tokens either side, or a range; clipped to the context).
        text=True returns the full rendered text instead."""
        c = self._get_ctx(name)
        if text:
            return {"text": c["text"]}
        if span:
            s, e = c["spans"][span]
            start, end = s - pad, e + pad
        start = max(0, 0 if start is None else start)
        end = min(len(c["ids"]), len(c["ids"]) if end is None else end)
        if end - start > 400:
            raise LabError("range > 400 tokens; narrow it or use text=true")
        return {"tokens": [[i, self.tok.decode([c["ids"][i]])] for i in range(start, end)], "spans": c["spans"]}

    def op_run(self, ctx: str, metric: dict | None = None, ivs: list | None = None, topk: int = 10, generate: int = 0):
        """Metric (clean and, if ivs given, intervened), top-k next tokens at the decision position, optional greedy
        generation (interventions applied at context positions during the whole generation). A metric {'logprobs': [tokens],
        'target': i, 'pos': 'decision'} (token ids or single-token strings) returns `logprobs` (and `logprobs_intervened`):
        the K candidates' full-vocabulary log-probs at that position, and as metric the margin log p(target) - max other;
        add precision="full" to the call for unrounded numbers."""
        c = self._get_ctx(ctx)
        riv = self._resolve_ivs(c, ivs)
        res = {}
        try:
            m = self._metric(c, metric)
            if "logprobs" in m:  # the K log-probs themselves (clean / intervened rows of one batch) beside the margin
                lps = self._eval_logprobs(c, m, [[], riv] if riv else [[]])
                res["logprobs"] = lps[0].tolist()
                vals = [self._lp_margin(m, x) for x in lps]
                if riv:
                    res["logprobs_intervened"] = lps[1].tolist()
            else:
                vals = self._eval_metric(c, m, [[], riv] if riv else [[]])
            res["metric"] = vals[0]
            if riv:
                res["metric_intervened"] = vals[1]
        except LabError as e:
            res["metric_note"] = str(e)
        lp = self._last_logprobs(c["ids"], riv)
        top = lp.topk(topk)
        res["top_next"] = [[self.tok.decode([int(i)]), float(v)] for v, i in zip(top.values, top.indices)]
        if generate:
            res["generation"] = self._generate(c, riv, generate)
        return res

    def _generate(self, c, riv, n):
        """Greedy decoding with a KV cache. Interventions act in the prefill (context positions only), so decoding
        the new tokens without hooks is exact."""
        self._need("generate", "generate")
        stop = self._stop_ids()
        x, _ = self._pad([c["ids"]])  # remapped contexts: position_ids reach the model via the _pad pre-hook
        kw = {"position_ids": torch.arange(x.shape[1], device=self.device)[None]} if self.arch.family == "hf_linear" else {}  # (no attention layer to size the cache)
        with self._forward_scope([riv]):  # the prefill is one trace; the ivs act there only, decoding the new tokens without them is exact
            o = nnrun.forward(self, nnrun.plan(self, [riv]), input_ids=x, use_cache=True, attention_mask=self._cache_mask(None), **kw)
        out = SimpleNamespace(logits=self._logits(o["last_hidden_state"]), past_key_values=o["past_key_values"])
        new, p = [], self._row_pos(c["ids"])[-1]
        for k in range(int(n)):
            nxt = int(out.logits[0, -1].argmax())
            if nxt in stop:
                break
            new.append(nxt)
            out = self.hf(input_ids=torch.tensor([[nxt]], device=self.device), past_key_values=out.past_key_values, use_cache=True,
                          attention_mask=self._cache_mask(None), position_ids=torch.tensor([[p + 1 + k]], device=self.device))  # = default T+k unless remapped
        return self.tok.decode(new)

    def op_compare(self, ctxs: list, metric=None, ivs: list | None = None):
        """Metric of several contexts under the same ivs (each context's own metric unless metric= is given: a dict or a
        name registered with metric_add). Returns {"metric": {ctx: value}}. Cost: one forward per context."""
        if not ctxs:
            raise LabError("ctxs is empty")
        vals = {}
        for n in ctxs:
            c = self._get_ctx(n)
            vals[n] = self._eval_metric(c, self._metric(c, metric), [self._resolve_ivs(c, ivs)])[0]
        return {"metric": vals}

    def op_patch_sweep(self, src: str, dst: str, site: str = "resid", layers="all", pos=None, metric: dict | None = None,
                       head: int | None = None):
        """Activation patching src -> dst at each (layer, position-set). pos: list of position specs (default
        ['decision']); each spec is patched as a set. Returns recovery = (m_patched - m_dst) / (m_src - m_dst),
        layers x pos. site: resid | attn | mlp | head (with head=h)."""
        cd, cs = self._get_ctx(dst), self._get_ctx(src)
        m = self._metric(cd, metric)
        Ls = list(range(self.L)) if layers == "all" else [int(x) for x in layers]
        pos = pos or ["decision"]
        if site == "mlp":
            for l in Ls:
                self._mlp(l)  # LabError (not a nan row) on layers without an MLP
        m_dst, m_src = self._eval_metric(cd, m, [[]])[0], self._eval_metric(cs, m, [[]])[0]
        sets, keys, skipped = [], [], {}
        for l in Ls:
            for p in pos:
                iv = {"kind": "patch", "site": site, "layer": l, "pos": p, "src": src}
                if site == "head":
                    iv["head"] = head
                try:  # a span whose length differs between src and dst cannot be aligned: nan, not a failed call
                    sets.append(self._resolve_ivs(cd, [iv]))
                    keys.append((l, json.dumps(p)))
                except LabError as e:
                    skipped[json.dumps(p)] = str(e)
        vals = dict(zip(keys, self._eval_metric(cd, m, sets))) if sets else {}
        den = m_src - m_dst
        rec = np.array([(vals[(l, json.dumps(p))] - m_dst) / den if (l, json.dumps(p)) in vals and abs(den) > 1e-6
                        else np.nan for l in Ls for p in pos]).reshape(len(Ls), len(pos))
        path = self._save(rec, f"patch_{site}_{src}_to_{dst}")
        out = {"m_dst": m_dst, "m_src": m_src, "layers": Ls, "pos": pos, "recovery": [[self._rd(x) for x in row] for row in rec], "array": path,
               **self._reuse_report()}
        if skipped:
            out["skipped_pos"] = skipped
        return out

    def op_head_sweep(self, src: str, dst: str, pos="decision", layers="all", metric=None, top: int = 15,
                      heads: list | None = None, together: bool = False):
        """Exact patching of attention-head outputs (o_proj input slice) src -> dst at pos, one head at a time.
        heads=[[l, h], ...] restricts the sweep to those heads (e.g. AtP's top-k: seconds instead of minutes);
        together=true patches the listed heads jointly and returns one recovery. Otherwise returns the top heads by
        |recovery| and saves the [layers, heads] array (unswept heads = nan). Cost ~0.2 s per head."""
        cd, cs = self._get_ctx(dst), self._get_ctx(src)
        m = self._metric(cd, metric)
        m_dst, m_src = self._eval_metric(cd, m, [[]])[0], self._eval_metric(cs, m, [[]])[0]
        if heads:
            ivs = [{"kind": "patch", "site": "head", "layer": int(l), "head": int(h), "pos": pos, "src": src} for l, h in heads]
            if together:
                v = self._eval_metric(cd, m, [self._resolve_ivs(cd, ivs)])[0]
                return {"m_dst": m_dst, "m_src": m_src, "heads": heads, "recovery": (v - m_dst) / (m_src - m_dst),
                        **self._reuse_report()}
            vals = self._eval_metric(cd, m, [self._resolve_ivs(cd, [iv]) for iv in ivs], batch=16)
            res = sorted(([int(l), int(h), self._rd((v - m_dst) / (m_src - m_dst))] for (l, h), v in zip(heads, vals)),
                         key=lambda x: -abs(x[2]))
            return {"m_dst": m_dst, "m_src": m_src, "per_head": res, **self._reuse_report()}
        Ls = list(range(self.L)) if layers == "all" else [int(x) for x in layers]
        units = self._head_units(Ls)
        sets = [self._resolve_ivs(cd, [{"kind": "patch", "site": "head", "layer": l, "head": h, "pos": pos, "src": src}])
                for l, h in units]
        vals = self._head_grid(Ls, units, self._eval_metric(cd, m, sets, batch=16))
        rec = (vals - m_dst) / (m_src - m_dst)
        path = self._save(rec, f"heads_{src}_to_{dst}")
        order = np.argsort(-np.abs(np.nan_to_num(rec)), axis=None)[:top]
        return {"m_dst": m_dst, "m_src": m_src, "layers": Ls,
                "top": [[Ls[i // self.H], int(i % self.H), self._rd(rec.flat[i])] for i in order],
                "sum_recovery": self._rd(np.nansum(rec)), "array": path, **self._reuse_report()}

    def op_ablate_sweep(self, ctx: str, unit: str = "head", mode: str = "zero", pos="decision", layers="all",
                        metric: dict | None = None, over: list | None = None, top: int = 15):
        """Ablate one unit at a time (unit: head | attn | mlp), mode zero or mean (mean over contexts `over`,
        default this context). Returns metric change (ablated - clean), top units by |change|."""
        c = self._get_ctx(ctx)
        m = self._metric(c, metric)
        Ls = list(range(self.L)) if layers == "all" else [int(x) for x in layers]
        base = self._eval_metric(c, m, [[]])[0]
        units = self._head_units(Ls) if unit == "head" else [(l, None) for l in Ls]
        sets = []
        for l, h in units:
            iv = {"kind": mode, "site": unit, "layer": l, "pos": pos}
            if h is not None:
                iv["head"] = h
            if mode == "mean":
                iv["over"] = over or [ctx]
            sets.append(self._resolve_ivs(c, [iv]))
        d = np.array(self._eval_metric(c, m, sets, batch=16)) - base
        arr = self._head_grid(Ls, units, d) if unit == "head" else d
        path = self._save(arr, f"ablate_{unit}_{ctx}")
        order = np.argsort(-np.abs(d))[:top]
        return {"clean": base, "top": [[units[i][0], units[i][1], round(float(d[i]), 3)] for i in order], "array": path}

    def op_atp(self, src: str, dst: str, site: str = "head", pos="decision", metric: dict | None = None, top: int = 15,
               method: str = "grad", ig_steps: int = 8, senders: list | None = None, receivers: list | None = None,
               layers: list | None = None, sender_pos="all", receiver_pos="decision", kv_pos="all"):
        """Attribution patching (first-order estimate of activation patching src -> dst for every unit at once):
        est = (act_src - act_dst) . d metric / d act, at dst, summed over the positions in `pos`.
        site 'head' -> [layers, heads]; 'resid' | 'attn' | 'mlp' -> [layers]. pos may be a list of specs for
        resid/attn/mlp (one column each). Reported as recovery fraction est / (m_src - m_dst) (raw estimates, with a note, when
        src and dst score the same). Cheap (one forward +
        backward on dst), but only an approximation: confirm top units with head_sweep / patch_sweep / run ivs.
        site='edge' scores sender -> receiver edges (like path_patch, others free): senders [l,h] | ['mlp',l] | ['embed'],
        receivers [l,h,'q'|'k'|'v'] (k/v named by the first head of the KV group) | ['mlp',l] | 'logits'; defaults: all
        of them (layers=[lo,hi] limits the default senders); sender_pos/receiver_pos/kv_pos pick the positions. Returns
        `edges` [{sender, receiver, score}] (recovery fractions, top by |score|, valid pairs only), n_edges, and a random
        `control` (max_abs); estimate only: confirm top edges with path_sweep. method='ig' (ig_steps) = integrated gradients."""
        if site == "edge" or method != "grad":  # edge attribution / integrated gradients: ops_eap.py
            return self._eap_atp(src, dst, site, method, pos, metric, top, ig_steps, senders, receivers, layers, sender_pos,
                                 receiver_pos, kv_pos)
        cd, cs = self._get_ctx(dst), self._get_ctx(src)
        m = self._metric(cd, metric)
        m_dst, m_src = self._eval_metric(cd, m, [[]])[0], self._eval_metric(cs, m, [[]])[0]
        specs = pos if isinstance(pos, list) and site != "head" else [pos]
        pos_sets = [self._pos(cd, p) for p in specs]
        src_pos = [self._map_pos(cd, cs, ps, sp) for ps, sp in zip(pos_sets, specs)]
        acts = {}

        prog = nnrun.Prog(self)  # the reads of the one forward + backward: every layer's site tensor keeps its gradient
        for l in range(self.L):
            if site == "head":
                prog.on_input(self._oproj(l), nnrun.store(acts, l, retain=True, tensor=lambda z: z))
            else:
                prog.on_output(self._site_mod(site, l), nnrun.store(acts, l, retain=True))
        prog.on_output(self.arch.embed, nnrun.need_grad)
        with torch.inference_mode(False), torch.enable_grad(), arch.grad_kernels(self.arch):
            if "probe" in m:
                v = self._dir(m["probe"]).to(self.device)
                v = v / v.norm()
                lay, pp = int(m["layer"]), self._pos(cd, m.get("pos", "decision"))
                cap = {}
                prog.on_output(self.layers[lay], nnrun.store(cap, "h"))
                ids, mask = self._pad([cd["ids"]])
                nnrun.forward(self, prog, input_ids=ids, attention_mask=mask)
                val = cap["h"][0, pp].float().mean(0) @ v.float()
                nrow = 1
            else:
                rows, pos_r, reads = self._readout_plan(cd, m)
                ids, mask = self._pad(rows)
                hs = nnrun.forward(self, prog, input_ids=ids, attention_mask=mask)["last_hidden_state"]
                lps = [torch.log_softmax(self._logits(hs[q, pp]).float(), -1) for q, pp in enumerate(pos_r)]
                val = sum(sg * lps[q][i, t] for q, i, t, sg in reads)
                nrow = len(rows)
            try:
                val.backward()
            except NotImplementedError as e:  # a fla kernel without a backward pass
                raise LabError(f"atp is not available for {self.arch.family}: the layer kernel has no backward pass ({e}). "
                               f"Use head_sweep (exact, seconds)") from None
        self.n_forward += 1
        kern = {"kernel": arch.GRAD_KERNEL[self.arch.family]} if self.arch.family in arch.GRAD_KERNEL else {}
        den = m_src - m_dst
        raw = abs(den) < 1e-6  # src and dst score the same: no recovery fraction exists, report the raw metric-change estimate
        if raw:
            den = 1.0
        if site == "head":
            est = np.zeros((self.L, self.H))
            for l in range(self.L):
                a = acts[l]
                if a.grad is None:  # layer after the probe layer: no effect on the metric
                    continue
                g = a.grad[:nrow].float().view(nrow, a.shape[1], *self.arch.heads[l]).cpu()
                ad = self._cached(dst, "head", l)  # the cached activation (same kernel as src's), so src == dst gives exactly 0
                sz = self._cached(src, "head", l)
                p, sp = pos_sets[0], src_pos[0]
                est[l, :self._nh(l)] = ((sz[sp] - ad[p])[None] * g[:, p]).sum((0, 1, 3)).numpy()
            rec = est / den
            path = self._save(rec, f"atp_head_{src}_to_{dst}")
            o = np.argsort(-np.abs(rec), axis=None)[:top]
            return {"m_dst": m_dst, "m_src": m_src, "sum_est_recovery": round(float(rec.sum()), 3),
                    "check": "first-order estimate; confirm with head_sweep heads=[top-k] (exact, seconds)",
                    "top": [[int(i // self.H), int(i % self.H), round(float(rec.flat[i]), 3)] for i in o], "array": path, **kern,
                    **({"note": "m_src == m_dst: values are raw metric-change estimates, not recovery fractions"} if raw else {})}
        est = np.zeros((self.L, len(specs)))
        for l in range(self.L):
            a = acts[l]
            if a.grad is None:
                continue
            g, ad = a.grad[:nrow].float().cpu(), self._cached(dst, site, l)
            sa = self._cached(src, site, l)
            for j, (p, sp) in enumerate(zip(pos_sets, src_pos)):
                est[l, j] = float(((sa[sp] - ad[p])[None] * g[:, p]).sum())
        rec = est / den
        path = self._save(rec, f"atp_{site}_{src}_to_{dst}")
        return {"m_dst": m_dst, "m_src": m_src, "pos": specs, "recovery_est": rec.round(3).tolist(), "array": path, **kern,
                **({"note": "m_src == m_dst: values are raw metric-change estimates, not recovery fractions"} if raw else {}),
                "check": "first-order estimate; residual-stream AtP is often poor at mid layers -- confirm with patch_sweep"}

    def op_attrib(self, ctx: str, spans: list | None = None, metric: dict | None = None, layer: int | None = None):
        """Gradient x input on one context: for each span, sum over its tokens of act . d metric / d act, where act is
        the token embedding (layer=None) or the residual stream after `layer`. No second context and no new input:
        the first-order share of the metric each span carries at this input (zero baseline). Also the gradient norm
        per span (sensitivity). spans default: every named span of the context."""
        c = self._get_ctx(ctx)
        m = self._metric(c, metric)
        if "probe" in m:
            raise LabError("attrib needs a readout metric (suffix/a/b), not a probe")
        names = spans or sorted(c["spans"])
        pos_sets = [self._pos(c, p) for p in names]
        acts = {}

        def keep(o):
            h = nnrun.act(o)
            if not h.requires_grad:
                h.requires_grad_(True)
            h.retain_grad()
            acts["h"] = h
        prog = nnrun.Prog(self)
        prog.on_output(self.arch.embed, nnrun.need_grad)
        prog.on_output(self.arch.embed if layer is None else self.layers[int(layer)], keep)
        with torch.inference_mode(False), torch.enable_grad(), arch.grad_kernels(self.arch):
            rows, pos_r, reads = self._readout_plan(c, m)
            ids, mask = self._pad(rows)
            hs = nnrun.forward(self, prog, input_ids=ids, attention_mask=mask)["last_hidden_state"]
            lps = [torch.log_softmax(self._logits(hs[q, pp]).float(), -1) for q, pp in enumerate(pos_r)]
            val = sum(sg * lps[q][i, t] for q, i, t, sg in reads)
            val.backward()
        self.n_forward += 1
        T = len(c["ids"])
        a, g = acts["h"].detach()[:, :T].float(), acts["h"].grad[:, :T].float()
        gxi = (a * g).sum(-1).sum(0).cpu()  # [T], summed over readout rows (they share the context tokens)
        gn = g.sum(0).norm(dim=-1).cpu()
        out = {name: {"gxi": round(float(gxi[p].sum()), 4), "grad_norm": round(float(gn[p].sum()), 4)}
               for name, p in zip(names, pos_sets)}
        return {"metric": round(float(val), 4), "site": "embed" if layer is None else f"resid after layer {layer}",
                "spans": out, "check": "first-order; signs and ranks are a guide, not effect sizes"}

    def op_attn(self, ctx: str, layers="all", query="decision", spans: list | None = None, top: int = 10):
        """Attention mass from the query position(s) (averaged) to each named span, per head. Returns the top
        heads per span and saves [layers, heads, spans]."""
        c = self._get_ctx(ctx)
        Ls = list(range(self.L)) if layers == "all" else [int(x) for x in layers]
        if all(self.arch.kind[l] in ("delta", "dplr", "ssd") for l in Ls):  # recurrent layers: exact implicit attention (ops_state.py)
            return self._attn_implicit(c, Ls, query, spans, top)
        fla = all(self._kvsoft(l) for l in Ls)  # fla transformer, the hybrids' softmax layers: kvmask probabilities
        if self.arch.hybrid and not fla:
            raise LabError("attn on a hybrid reads one layer kind per call: pass layers=[...] all linear or all softmax "
                           f"(kinds {self.arch.kind})")
        if not fla:
            self._need("hf_attention", "attn")
        missing = [s for s in (spans or []) if s not in c["spans"]]
        spans = [s for s in (spans or sorted(c["spans"])) if s in c["spans"]]
        q = self._pos(c, query)
        if fla:
            _, got = self._forward([c["ids"]], [[]], capture={"k:p": Ls}, lp_pos=[[]])
            got["attnw"] = got["k:p"]
        else:
            self.hf.set_attn_implementation("eager")
            try:
                _, got = self._forward([c["ids"]], [[]], capture={"attnw": Ls}, lp_pos=[[]])
            finally:
                self.hf.set_attn_implementation(self.attn_impl)
        A = np.zeros((len(Ls), self.H, len(spans)))
        for i, l in enumerate(Ls):
            w = got["attnw"][l][0][:, q].float().mean(1)  # [H, T]
            for j, s in enumerate(spans):
                ps = self._pos(c, s)
                A[i, :w.shape[0], j] = w[:, ps].sum(-1).numpy()
        path = self._save(A, f"attn_{ctx}")
        out = {}
        for j, s in enumerate(spans):
            o = np.argsort(-A[:, :, j], axis=None)[:top]
            out[s] = [[Ls[k // self.H], int(k % self.H), round(float(A[:, :, j].flat[k]), 3)] for k in o]
        return {"spans": spans, "skipped_missing": missing, "top_heads": out, "array": path}

    def _sandwich_norms(self) -> bool:
        """True for decoder layers that normalise the attention / MLP output before the residual add (Gemma 2)."""
        return hasattr(self.layers[0], "post_feedforward_layernorm")

    def _final_scale(self, x_final: torch.Tensor):
        """Frozen final-norm factor at one position: effective weight / sigma(x). RMS norms: eps from variance_epsilon /
        eps (None: the dtype's, as nn.RMSNorm), effective weight probed as norm(1) * sqrt(1 + eps) (covers the
        '1 + w' convention); LayerNorm: w / sqrt(var(x) + eps) (the centring is in _final_u)."""
        nm = self.arch.final_norm
        x = x_final.float()
        eps = getattr(nm, "variance_epsilon", getattr(nm, "eps", None))
        if eps is None:
            eps = torch.finfo(nm.weight.dtype).eps
        if isinstance(nm, torch.nn.LayerNorm):
            return nm.weight.float().cpu() / torch.sqrt(x.var(unbiased=False) + eps)
        if self.arch.family in ("hf_softmax", "hf_mamba2"):  # plain `weight * x / rms`
            return nm.weight.float().cpu() / torch.sqrt((x ** 2).mean() + eps)
        w = nm(torch.ones(1, self.d, dtype=nm.weight.dtype, device=nm.weight.device))[0].float().cpu() * (1 + eps) ** 0.5
        return w / torch.sqrt((x ** 2).mean() + eps)

    def _final_u(self, du: torch.Tensor, x_final: torch.Tensor):
        """(u, const) with du . final_norm(x) = u . x + const at the frozen position: LayerNorm centres x (u - mean u) and
        adds its bias (const)."""
        nm = self.arch.final_norm
        u = du * self._final_scale(x_final)
        if not isinstance(nm, torch.nn.LayerNorm):
            return u, 0.0
        b = getattr(nm, "bias", None)
        return u - u.mean(), (float(du @ b.float().cpu()) if b is not None else 0.0)

    def op_dla(self, ctx: str, metric: dict | None = None, top: int = 15):
        """Direct logit attribution of the metric's first-token logit difference (a vs b) at the readout position
        (last suffix token), per attention head and per MLP, with the final norm frozen. Contributions sum to the
        logit diff minus the embedding term (and, for LayerNorm models, the final norm's bias term "const"). Mamba2: the
        gated norm couples the heads; the o_proj-input slices are still well defined and sum to the layer's output."""
        self._need("token_embed_input", "dla")
        if self._sandwich_norms():
            raise LabError("dla assumes head/MLP outputs add straight into the residual; this model normalises them first "
                           "(Gemma-2 post-attention / post-feedforward norms), so per-head DLA is not additive. Use "
                           "ablate_sweep or head_sweep instead")
        c = self._get_ctx(ctx)
        m = self._metric(c, metric)
        base = list(c["ids"]) + self._enc(m.get("suffix", ""))
        ta, tb = self._enc(m["a"])[0], self._enc(m["b"])[0]
        Ls = list(range(self.L))
        Lm = [l for l in Ls if self.arch.mlp[l] is not None]  # Mamba2 has no MLPs
        _, got = self._forward([base], [[]], capture={"head": Ls, "mlp": Lm, "resid": [self.L - 1]})
        p = len(base) - 1
        u, const = self._final_u((self.W_U[ta] - self.W_U[tb]).float().cpu(), got["resid"][self.L - 1][0, p])
        heads = np.zeros((self.L, self.H))
        mlps = np.zeros(self.L)
        for l in Ls:
            Wo = self._oproj(l).weight.float().cpu()  # [d, H*hd]
            z = got["head"][l][0, p]  # [H, hd]
            hd = self._hd(l)
            for h in range(self._nh(l)):
                heads[l, h] = float(u @ (Wo[:, h * hd:(h + 1) * hd] @ z[h]))
            if l in Lm:
                mlps[l] = float(u @ got["mlp"][l][0, p])
        lp = self._last_logprobs(base, [])
        actual = float(lp[ta] - lp[tb])
        path = self._save(heads, f"dla_heads_{ctx}")
        o = np.argsort(-np.abs(heads), axis=None)[:top]
        om = np.argsort(-np.abs(mlps))[:8]
        return {"logit_diff_actual": actual, "sum_heads": float(heads.sum()), "sum_mlps": float(mlps.sum()),
                "top_heads": [[int(i // self.H), int(i % self.H), round(float(heads.flat[i]), 3)] for i in o],
                "top_mlps": [[int(i), round(float(mlps[i]), 3)] for i in om], "array": path,
                **({"const": const} if const else {})}

    def op_lens(self, ctx: str, metric: dict | None = None, layers="all", ivs: list | None = None, topk: int = 1,
                pos=None, kind: str = "logit"):
        """Logit lens per layer: final norm + unembedding on the residual. Default: at the readout position, the metric's
        first-token logit diff (a - b) and the top token. topk > 1: the top-k tokens (with probabilities) instead of one.
        pos (span / position list / "all"): read at those context positions instead (log-probs averaged over them; the
        metric suffix is not appended), e.g. pos="assistant" to look at what the model holds before it answers. With no
        metric on the call or the context, logit_diff is omitted. kind=tuned|jacobian reads through a fitted lens (lens_fit)
        and adds "control_logit": the same readout under the plain logit lens."""
        self._lens_get(kind)
        c = self._get_ctx(ctx)
        m = self._metric(c, metric) if (metric or c.get("metric")) else None
        base = list(c["ids"]) + (self._enc(m.get("suffix", "")) if m and pos is None else [])
        ps = [len(base) - 1] if pos is None else self._pos(c, pos)
        Ls = list(range(self.L)) if layers == "all" else [int(x) for x in layers]
        riv = self._resolve_ivs(c, ivs)
        _, got = self._forward([base], [riv], capture={"resid": Ls})
        out = []
        nm = self.arch.final_norm
        for l in Ls:
            x = self._lens_map(kind, l, got["resid"][l][0, ps].to(self.device))
            lp = torch.log_softmax(self._logits(nm(x.to(nm.weight.dtype))).float(), -1).mean(0)
            row = [l]
            if m:
                ta, tb = self._enc(m["a"])[0], self._enc(m["b"])[0]
                row.append(round(float(lp[ta] - lp[tb]), 3))
            if topk > 1:
                v, ix = lp.topk(int(topk))
                row.append([[self.tok.decode([int(i)]), round(float(e), 4)] for e, i in zip(v.exp(), ix)])
            else:
                row.append(self.tok.decode([int(lp.argmax())]))
            out.append(row)
        res = {"per_layer": out, "cols": ["layer"] + (["logit_diff"] if m else []) + (["top_tokens"] if topk > 1 else ["top_token"]),
               "positions": ps}
        if kind != "logit":
            res["kind"] = kind
            res["control_logit"] = self.op_lens(ctx, metric, layers, ivs, topk, pos)["per_layer"]
        return res

    # ------------------------------------------------------------------ directions & weight space
    def op_dir_diffmeans(self, name: str, pos_ctxs: list, neg_ctxs: list, layer: int, pos="decision", site: str = "resid"):
        """Direction = mean activation over pos_ctxs minus mean over neg_ctxs at (site, layer, pos). site: resid | attn |
        mlp | head... or a reader-space site (what the weights read, behind the norm): resid_norm (attention input of
        `layer`), mlp_norm (MLP input), final_norm (lm_head input; `layer` ignored), mlp_hidden (down_proj input, width =
        intermediate size). `vocab` (the tokens the direction's unembedding row-space points at) is returned for the sites whose
        vectors the unembedding can read (resid, attn, mlp, final_norm)."""
        def mean(ns):
            v = []
            for n in ns:
                c = self._get_ctx(n)
                v.append(self._cached(n, site, layer)[self._pos(c, pos)].mean(0))
            return torch.stack(v).mean(0)
        vec = mean(pos_ctxs) - mean(neg_ctxs)
        self.dirs[name] = {"vec": vec, "layer": layer, "site": site, "norm": float(vec.norm()), "how": "diffmeans",
                           "pos_ctxs": pos_ctxs, "neg_ctxs": neg_ctxs}
        out = {"name": name, "norm": float(vec.norm()), "dim": int(vec.numel())}
        if vec.numel() == self.d and site in ("resid", "attn", "mlp", "final_norm"):
            out["vocab"] = self._vocab(vec)
        return out

    def op_dir_tokens(self, name: str, a: str, b: str | None = None):
        """Direction = unembedding row of token a (minus row of b)."""
        ta = self._enc(a)[0]
        vec = self.W_U[ta].float().cpu()
        if b:
            vec = vec - self.W_U[self._enc(b)[0]].float().cpu()
        self.dirs[name] = {"vec": vec, "how": f"unembed {a!r} - {b!r}", "unembed": True, "norm": float(vec.norm())}
        return {"name": name, "norm": float(vec.norm())}

    def op_dir_save(self, name: str, vector: list, note: str = "", dim: int | None = None):
        """Register an arbitrary vector of any length as a direction: model width d (a residual-stream direction: steering,
        probes, project_out, rank-1 u / v of an o_proj / down_proj), the intermediate size (a down_proj input / mlp_hidden
        vector: the v of a down_proj rank-1 edit), a head size, a vocabulary row... dim=n asserts the length. Ops that need a
        particular width check it and name what they need (edit_apply u= / v= say which side of which parameter the length must
        fit). Returns {"name", "dim", "norm"}."""
        try:
            v = torch.tensor(vector, dtype=torch.float32)
        except (TypeError, ValueError, RuntimeError) as e:
            raise LabError(f"vector must be a flat list of numbers: {e}")
        if v.dim() != 1 or v.numel() == 0:
            raise LabError(f"vector must be a non-empty flat list of numbers, got shape {tuple(v.shape)}")
        if not bool(torch.isfinite(v).all()):
            raise LabError("vector has non-finite entries")
        if dim is not None and v.numel() != int(dim):
            raise LabError(f"dim={int(dim)} but the vector has {v.numel()} entries")
        self.dirs[name] = {"vec": v, "how": note or "user", "norm": float(v.norm())}
        return {"name": name, "dim": int(v.numel()), "norm": float(v.norm())}

    def _dir_width(self, spec, width: int, what: str) -> torch.Tensor:
        """_dir(spec) as float32, checked to have `width` entries (a LabError naming what needs it, else)."""
        v = self._dir(spec).float()
        if v.shape != (width,):
            nm = f"direction {spec!r}" if isinstance(spec, str) else "the vector"
            raise LabError(f"{nm} has {v.numel()} entries but {what} needs {width} (dir_save accepts any length; dirs of "
                           f"{self.d} are residual-stream directions)")
        return v

    def op_dir_project(self, dir: str, ctxs: list, layer: int, pos="decision", site: str = "resid"):
        """Projection of activations onto a (unit) direction for several contexts."""
        v = self._dir(dir)
        v = v / v.norm()
        out = {}
        for n in ctxs:
            a = self._cached(n, site, layer)[self._pos(self._get_ctx(n), pos)].mean(0)
            out[n] = float(a @ self._dir_width(v, a.numel(), f"site {site!r}"))
        return out

    def op_dir_cos(self, a: str, b: str):
        """Cosine similarity of two registered directions."""
        va, vb = self._dir(a), self._dir(b)
        if va.shape != vb.shape:
            raise LabError(f"directions have different lengths: {a!r} {tuple(va.shape)}, {b!r} {tuple(vb.shape)}")
        return {"cos": float(va @ vb / (va.norm() * vb.norm()))}

    def _vocab(self, vec: torch.Tensor, k: int = 12):
        if vec.numel() != self.d:
            raise LabError(f"a vocabulary readout needs a residual-width direction ({self.d} entries), got {vec.numel()}")
        lo = self.W_U.float().cpu() @ vec.float()
        t, b = lo.topk(k), (-lo).topk(k)
        return {"top": [self.tok.decode([int(i)]) for i in t.indices], "bottom": [self.tok.decode([int(i)]) for i in b.indices]}

    def op_dir_vocab(self, dir: str, k: int = 15, kind: str = "logit", layer: int | None = None):
        """Weight-space readout: tokens whose unembedding aligns most / least with the direction. kind=tuned|jacobian
        first maps the direction through the fitted lens at `layer` (default: the direction's own layer); the plain
        logit readout comes back as "control_logit"."""
        v = self._dir(dir)
        if kind == "logit":
            return self._vocab(v, k)
        if layer is None and isinstance(dir, str):
            layer = self.dirs[dir].get("layer")
        return {**self._vocab(self._lens_dir(kind, layer, v), k), "kind": kind, "layer": layer, "control_logit": self._vocab(v, k)}

    def op_head_ov(self, layer: int, head: int, tokens: list | None = None, dir: str | None = None, k: int = 10):
        """Weight-space view of a head's OV circuit. tokens: for each input token, top output tokens of
        W_U · W_O,h · W_V,h · embed(token) (pre-norm, ignores input norm scale). dir: tokens a residual direction is
        mapped to by this head. Also reports the head's alignment of its output with `dir` if both given."""
        self._need("softmax", "head_ov", layer)
        self._need("separate_qkv", "head_ov", layer)
        self._need("input_norm", "head_ov", layer)
        kvh = head // (self.H // self.arch.KV)
        att = self._mix(layer)
        Wv = att.v_proj.weight.float().cpu()[kvh * self.hd:(kvh + 1) * self.hd]  # [hd, d]
        Wo = self._oproj(layer).weight.float().cpu()[:, head * self.hd:(head + 1) * self.hd]  # [d, hd]
        ln = self._ln_attn(layer).weight.float().cpu()
        E = self.arch.embed.weight
        out = {}
        for t in tokens or []:
            x = E[self._enc(t)[0]].float().cpu()
            x = x / torch.sqrt((x ** 2).mean()) * ln
            out[t] = self._vocab(Wo @ (Wv @ x), k)
        if dir:
            v = self._dir(dir)
            x = v / torch.sqrt((v ** 2).mean()) * ln
            y = Wo @ (Wv @ x)
            out[f"dir:{dir}"] = {**self._vocab(y, k), "gain": float(y.norm() / x.norm())}
        sv = torch.linalg.svdvals(Wo @ Wv)[:5]
        return {"layer": layer, "head": head, "kv_head": kvh, "ov_top_singular_values": [round(float(s), 3) for s in sv], "maps": out}

    def op_neuron(self, layer: int, index: int, k: int = 12):
        """Weight-space view of MLP neuron: tokens its output (down_proj column) promotes/suppresses, and tokens
        whose embedding most activates its gate/up rows."""
        mlp = self._mlp(layer)
        if not hasattr(mlp, "gate_proj"):
            raise LabError(arch.refusal(self.arch, "neuron", "gated_mlp", layer))
        out_vec = mlp.down_proj.weight.float().cpu()[:, index]
        E = self.arch.embed.weight.float().cpu()
        g = E @ mlp.gate_proj.weight.float().cpu()[index]
        return {"writes": self._vocab(out_vec, k), "read_by_gate_top": [self.tok.decode([int(i)]) for i in g.topk(k).indices]}

    def op_weights_edit(self, param: str, op: str, dir: str | None = None, index=None, factor: float = 0.0, side: str = "out"):
        """Reversible weight edit. op: 'project_out' (remove dir from the matrix's output space, side='out', or input
        space, side='in'), 'scale' (multiply rows (side='out') or columns (side='in') `index` by factor).
        param: full name, e.g. model.layers.20.mlp.down_proj.weight. Undo with weights_reset."""
        P = dict(self.hf.named_parameters())
        if param not in P:
            raise LabError(f"unknown param; e.g. {list(P)[:3]}")
        W = P[param]
        if param not in self.orig_weights:
            self.orig_weights[param] = W.detach().clone().cpu()
        with torch.no_grad():
            if op == "project_out":
                v = self._dir(dir).to(W.device, W.dtype)
                v = v / v.norm()
                if side == "out":
                    W -= torch.outer(v, v @ W)
                else:
                    W -= torch.outer(W @ v, v)
            elif op == "scale":
                idx = torch.tensor(index if isinstance(index, list) else [index])
                if side == "out":
                    W[idx] *= factor
                else:
                    W[:, idx] *= factor
            else:
                raise LabError("op must be project_out or scale")
        self.cache.clear()
        return {"edited": param, "active_edits": sorted(self.orig_weights)}

    def op_weights_reset(self):
        """Undo every weights_edit (restores the original tensors)."""
        P = dict(self.hf.named_parameters())
        with torch.no_grad():
            for k, v in self.orig_weights.items():
                P[k].copy_(v.to(P[k].device))
        n = len(self.orig_weights)
        self.orig_weights.clear()
        self.cache.clear()
        return {"restored": n}

    # ------------------------------------------------------------------ bookkeeping
    def op_note(self, text: str):
        """Write a hypothesis / conclusion into the journal (no computation)."""
        return {"noted": text}

    def op_journal(self, n: int = 20):
        """Last n journal entries (every call: args, result summary, seconds, forward passes)."""
        if not self.journal_path.exists():
            return {"entries": []}
        lines = self.journal_path.read_text().splitlines()[-n:]
        return {"entries": [json.loads(x) for x in lines]}

    def _save(self, arr, stem):
        if self.__dict__.get("_save_off"):  # inside a null run (ops_null.py): hundreds of sweeps, no files
            return None
        p = self.workdir / "arrays" / f"{stem}_{int(time.time() * 1000) % 10**8}.npy"
        np.save(p, arr)
        return str(p.resolve())

    def _drop_cache(self, name):
        for k in [k for k in self.cache if k[0] == name]:
            del self.cache[k]

    def _rd(self, x, nd=3):
        """A sweep's summary number: rounded to nd decimals, to the call's `precision` when one is set, unrounded with
        precision="full" (Engine.call)."""
        p = getattr(self, "_prec", None)
        return float(x) if p == "full" else round(float(x), nd if p is None else p)

    def call(self, op: str, args: dict):
        """Run op_<op>(**args), round every float of the result (4 decimals; the call-level arg `precision` = n decimals,
        or "full" for unrounded numbers, also in the sweeps' own 3-decimal summaries) and journal it."""
        fn = getattr(self, f"op_{op}", None)
        if fn is None:
            raise LabError(f"unknown op {op!r}; see `interpctl help`")
        kw = dict(args)
        prec = kw.pop("precision", None)
        if not (prec is None or prec == "full" or (isinstance(prec, int) and not isinstance(prec, bool) and 0 <= prec <= 15)):
            raise LabError(f"precision must be an int 0..15 (decimals) or 'full' (unrounded), got {prec!r}")
        t0, f0 = time.time(), self.n_forward
        self._prec = prec
        self._nf_begin()  # metric evaluations of this call, for the noise floor (noise.py)
        self._claim_note_call(op, kw)  # contexts named in the args count as looked at (claim checker's held-out rule)
        try:
            with torch.inference_mode():  # grad mode is thread-local; server handlers run off the main thread
                res = fn(**kw)
                if op in noise.SPECS:
                    res = self._nf_attach(op, res)  # bf16 / fp16 only
                res = res if prec == "full" else _r(res, 4 if prec is None else prec)
        finally:
            self._prec = None
            self._nf_end()
            self.__dict__.pop("_op_now", None)
            import gc
            gc.collect()
            if self.device == "mps":
                torch.mps.empty_cache()
            elif self.device.startswith("cuda"):
                torch.cuda.empty_cache()
        entry = {"t": time.strftime("%H:%M:%S"), **({"role": self.role} if self.role != "admin" else {}), "op": op, "args": args, "secs": round(time.time() - t0, 2),
                 "forwards": self.n_forward - f0, "result": res if len(json.dumps(res)) < 4000 else "(large; see array)"}
        with open(self.journal_path, "a") as f:
            f.write(json.dumps(entry) + "\n")
        return res

    def ops_help(self):
        import inspect

        return {k[3:]: f"args{inspect.signature(getattr(self, k))}\n" + (getattr(self, k).__doc__ or "").strip()
                for k in sorted(dir(self)) if k.startswith("op_")}


noise.document_ops(Engine)  # append the noise-floor paragraph to the docstrings of the ops that report it


def _no_grad_entry_points(cls) -> None:
    """Every way into the engine runs without autograd: __init__, call() and each op_* (ops that need gradients open
    torch.enable_grad() themselves). Scoped per call, so importing interpctl leaves the caller's grad mode alone."""
    for name in ("__init__", "call", *[k for k in dir(cls) if k.startswith("op_")]):
        fn = getattr(cls, name)
        if not getattr(fn, "_interpctl_no_grad", False):
            wrapped = torch.no_grad()(fn)
            wrapped._interpctl_no_grad = True
            setattr(cls, name, wrapped)


_no_grad_entry_points(Engine)
