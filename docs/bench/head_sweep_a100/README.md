# Head sweep on an A100: interpctl vs plain nnsight

`results.json` is the recorded data (`raw/*.json`: per-run times and every head's recovery, one file per model and implementation) behind the speed figure on the project page. Every number is a wall-clock time of one
full exact head sweep on one NVIDIA A100-SXM4-80GB in fp32 (TF32 off).

**The job.** Patch every attention head of every layer (Qwen3-1.7B: 28 x 16 = 448 heads; Qwen3-8B: 36 x 32 = 1152) from a clean
context into a corrupt one at the decision (last) position, one head at a time, and read the logit difference of two answer tokens
there. Recovery = (patched - corrupt) / (clean - corrupt). Two context pairs, the same for every implementation:

- `case1`: case 1 of `scripts/site_cases.sh`, "Fact: the Eiffel Tower / Colosseum is located in the city of", ` Paris` vs ` Rome` (13 tokens).
- `long357`: two long contexts (357 tokens) that differ in one early word, ` yes` vs ` no`.

**Implementations** (`scripts/bench_head_sweep_a100.py`)

| key | what it is |
|---|---|
| `interpctl` | `Engine.call("head_sweep")` from this checkout, in-process |
| `naive` | plain nnsight, one `trace` per head, the whole prompt re-run each time |
| `batched` | plain nnsight, 64 heads per trace (a batch of identical prompts, one patch per row), the whole prompt re-run |
| `prefix` | plain nnsight with hand-written prefix-KV reuse: the prompt minus its last token runs once with `use_cache=True`; each batch of 64 heads is one trace of the last token on a copy of that cache |

The baselines use nnsight 0.8's `TransformersModel` with `sdpa` attention, run under `torch.inference_mode()` (as the engine does) and
pass `logits_to_keep=1` (the engine also runs the LM head at the decision position only). Each timed run covers every forward
from token ids to the [layers, heads] array, clean passes included; interpctl's activation cache is cleared before each run so its
source forward is included too. Protocol: one untimed warm-up run, then the median and minimum of 5 timed runs (one timed run if the warm-up
took more than 10 minutes; `n_runs` in the JSON says which). `max_abs_diff_vs_interpctl` is the largest absolute difference over all heads' recovery
against interpctl's own result (`precision="full"`, unrounded); all four agree within 1e-4 (the check is in `results.json`).

## Rerun

Needs `interpctl` importable (`PYTHONPATH=<checkout>/src`), torch, transformers, nnsight 0.8.x, nnterp, a CUDA GPU and the model weights
(`HF_HOME`, `HF_HUB_OFFLINE=1` for a cache).

```bash
python scripts/bench_head_sweep_a100.py all --out docs/bench/head_sweep_a100 --commit $(git rev-parse --short HEAD)
# one piece: python scripts/bench_head_sweep_a100.py run Qwen/Qwen3-1.7B prefix --out DIR [--cases case1]; then `combine --out DIR`
```

`all` runs each (model, implementation) in its own process (one model in GPU memory at a time) and writes `raw/*.json` (times, recoveries) and `results.json`.
The recorded run was one Slurm job on one A100 for all of it:

```bash
#SBATCH -p <gpu partition> --gres gpu:1 -c 8 --mem 128G --time 08:00:00
export HF_HOME=<hf cache> HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
PYTHONPATH=<src-checkout>/src <env>/bin/python scripts/bench_head_sweep_a100.py all --out <out> --commit <short hash>
```

## Reading the numbers

Fixed costs are inside every figure: interpctl's include its source-context forward and the single prefix pass; the baselines include their clean
forwards. The `naive` and `batched` rows re-run the whole prompt for every head, so they scale with prompt length; `prefix` and `interpctl` do not
(a patch at the last position only needs the last token, with the earlier keys / values reused). Run-to-run spread is small (see `runs_s`); the
runs of one implementation are consecutive in a single process, and the four implementations of a model ran one after the other in the same job, on the same GPU.
