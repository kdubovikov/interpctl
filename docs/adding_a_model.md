# Adding a model

Most models need no code. Start the server with `--check` and it tells you which ops hold on your model. This page covers
that check, the four kinds of model you may bring, and what to change in the code for each kind.

## 1. Will it work on my model?

Run the support harness on the model when the server starts.

```bash
interpctl serve --model Qwen/Qwen3-1.7B --check          # quick mode
interpctl check                                          # the report, as JSON
interpctl check --text                                   # the same report as a table
```

The harness calls every op with small valid arguments and checks the op's identity where one exists. For example,
patching a context into itself must change nothing. The check needs a fresh session because the harness creates contexts,
datasets and edits under fixed names. `--check` runs it before the server accepts calls and caches the report. On a server
started without `--check`, the first `interpctl check` runs it if nothing has been loaded yet, and later requests are
refused. The session is empty again after the check.

The report puts every op in one group.

| group | meaning | what to do |
|---|---|---|
| `trusted` | the op ran and its identity check held | use it |
| `unverified` | the op returned without error, and nothing checked the numbers | use it, and check its numbers on a case you understand |
| `refused` | the op declined to run on this model | use the alternative the message names (`alternative`) |
| `failed` | the op crashed, failed its identity check, or left state on the model | do not use it; open an issue with the `detail` entry |
| `not_checked` | the op was skipped in this run | see the reason |

Quick mode skips `composition`, `edit_from_model`, `diff_run`, `edit_export_lora`, `mlp_cov` and `null_test`. These six are slow, or
load a second copy of the model. `interpctl check full=true` (or `serve --check=full`) runs them too. A full run on
Qwen3-1.7B takes about two and a half minutes on an A100 in fp32, and `composition` accounts for most of it. The `trace` op
is checked only on a server started with `--allow-trace`.

The identities hold to about 1e-4 in float32. On a model that runs in bfloat16 the check runs every op but judges no
identity, so `trusted` stays empty and the report says why (`identities_judged: false`). Restart with `--dtype float32` to
judge them.

`interpctl check save=DIR/` writes the report as `DIR/real_<model>.json`, the format of the real-checkpoint columns in
the [support matrix](support_matrix.md). Run it in full mode on a GPU in fp32 and send the file with a pull request to add
your checkpoint to the matrix (section 3).

## 2. Four kinds of model

**Another checkpoint of a tested family.** A Llama fine-tune or a larger Qwen3 behaves like its family's column in the
support matrix. Run `serve --check` to confirm. No code changes.

**A standard dense decoder that nnterp supports.** interpctl reads every Hugging Face family through nnterp's standard
module names, so Mistral, Qwen2, Phi-3, OLMo-2, GPT-2 and most other decoders load and run the generic ops. Ops that need
something the layout lacks are refused with the reason. To make the family part of the tested matrix, add a column
(section 3). If its attention is standard, the head-internal ops may also apply (section 4).

**An unusual dense layout.** Fused projections, norms after the sublayers or learned position embeddings turn off the
views that depend on them. The refusals come from capability flags in `arch.describe`, and each names an alternative.
Supporting such a view takes code in the op itself. Add the column first so the matrix shows the gap.

**A new recurrent kernel.** A new linear-attention or state-space mixer needs an adapter in `arch.py` and the state ops
in `recurrent/` (section 5).

## 3. Add a tested column

One command adds a family to the matrix.

```bash
python scripts/gen_support_matrix.py --add gemma3=google/gemma-3-1b-it --about "Gemma-3: five sliding layers per global one"
```

It downloads the model's `config.json` once (a gated repository needs `HF_TOKEN`) and shrinks it with
`support.shrink_config`. The tiny model has d=64, 4 layers, 4 heads (2 KV heads when the source uses grouped-query
attention), head size 16 and MLP width 128, with the mock tokenizer's vocabulary. The shrink keeps the mix of layer types,
the tied-embeddings setting and an active sliding window (shrunk to 8). MoE layers become 4 experts with top-2 routing. A
multimodal config gives its text decoder. Configs that need remote code (`auto_map`) are refused.

The command writes three files and prints a one-paragraph summary.

- `src/interpctl/tiny_configs/gemma3.json`, the tiny config with its source (`_source`) and description (`_about`)
- `docs/bench/support/mock_gemma3.json`, the harness results on the tiny model (CPU)
- `docs/support_matrix.md`, regenerated with the new column

Every file in `tiny_configs/` is a harness column, so `tests/test_lab_support.py` runs the family from then on and fails
if its outcome changes. The argument after `=` may also be a local directory or `config.json`. `--out-dir` and `--matrix`
send the results elsewhere, for a dry run.

Checklist for the pull request:

- [ ] the three files above, committed together
- [ ] no op in the new column is `CRASH`, `BROKEN` or `chk?`, or the PR fixes it
- [ ] every refusal in the new column is one you expect for the layout, and `GUARDS` in `scripts/gen_support_matrix.py`
      matches the refusals that protect against wrong numbers
- [ ] `pytest` passes
- [ ] optional: a real-checkpoint column from `interpctl check full=true save=DIR/` (or `scripts/support_real.py`) on a GPU
      in fp32, with the checkpoint added to `REAL_ORDER`, `REAL_SHORT` and `REAL_OF` in `scripts/gen_support_matrix.py`

## 4. Enable the head-internal ops

Five ops recompute the attention block by hand: `composition`, `das`, `head_qk`, `head_sources` and `qk_attrib`. They
are enabled per model type by the `head_math` flag (`arch._head_math`), because a layout they do not model would give
wrong numbers. The probe tests them on your model without enabling anything.

```bash
interpctl serve --model <your model> --dtype float32 &
interpctl check head_math=probe --text
```

The probe applies to Hugging Face softmax models with separate q/k/v/o projections and the standard attention interface.
It switches the flag on for the run, checks each op against the model's own eager attention logits and weights, and
switches it back. When all five pass, the report lists the next steps.

1. Add the model type to `HEAD_MATH_TYPES` in `src/interpctl/arch.py`.
2. Add a tested column for the family (section 3), so the matrix shows the five ops as `ok`.
3. Add the family to the parametrized cases in `tests/test_lab_headmath.py`.

`HEAD_MATH_TYPES` admits only layouts without per-head q/k norms today. A listed type with per-head q/k norms (Gemma-3,
for example) needs `_head_math` relaxed first. When an op fails, the identity text names the quantity that differs. The
recomputation in `headmath.py` then needs code for that layout.

## 5. A new recurrent kernel

A new recurrent mixer touches the architecture adapter, the kernel dispatch and the harness. Work through the list in
order.

- [ ] **`arch.describe` branch.** Map the mixer to a family and a layer kind, give its module paths (`_paths` for fla,
      `_nn_paths` for Hugging Face models) and its head geometry (`geom`: heads, head size, KV heads).
- [ ] **`arch._state_elems`.** Return the number of state elements per layer, so prefix-cache sizing is right.
- [ ] **Kernel dispatch in `recurrent/`.** Route the layer's kernel through the dispatcher (`ops_state._install_kernels`)
      so `kernel`, `state` and `conv_tap` interventions reach it. Select the exact recurrent kernel where the chunked one
      is inexact, as `xarch.exact_kernels` does for RWKV-7.
- [ ] **Gradients.** Add the family to `arch.GRAD_KERNEL` and give `arch.grad_kernels` the kernel that runs under autograd
      (`atp`, `attrib`).
- [ ] **Flags.** Set `prefix_cache`, `drop_mask` and `generate` in `describe` to what the cache and the attention mask of
      the family actually support.
- [ ] **Mock and column.** Add a tiny mock (`arch.mock`) and a harness column in `support.FAMILIES`, then run
      `python scripts/gen_support_matrix.py --run <column>`.
- [ ] **Implicit-attention identity.** `state_attn` and `head_stats` must reconstruct the layer output from the implicit
      attention (`recon_rel_err` at most 1e-4 in the harness).
- [ ] **Real checkpoint.** Run `scripts/support_real.py` on a GPU in fp32 and commit `real_<model>.json`.
