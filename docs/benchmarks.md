# Benchmarks

## Head sweep on a laptop CPU

Prefix reuse makes interpctl's `head_sweep` the fastest of five implementations of the same exact sweep on a small
random-weight model. All five give the same per-head results to within 3e-6.

The sweep patches each of the model's 64 heads from a source context into a destination context at the last position,
one head at a time, and reads logp(" yes") − logp(" no"). A head's output is its slice of the `o_proj` input. Each
implementation's time is the minimum of three repeats after a warm-up.

| implementation | time (s) | max abs difference from the first row |
|---|---|---|
| interpctl `head_sweep`, prefix reuse on (the default) | 0.33 | 0 |
| interpctl `head_sweep`, prefix reuse off | 0.83 | 2.9e-6 |
| hand-written hooks, 16 patched rows per forward, logits at the last position only | 0.66 | 2.9e-6 |
| hand-written hooks, one forward per head | 1.82 | 2.9e-6 |
| nnsight 0.8.3, one `trace` per head | 0.99 | 1.9e-6 |

Prefix reuse accounts for the gap. interpctl computes the keys and values of the shared prefix once and re-runs only the
last position for each head. With reuse off, interpctl is slower than the batched hand-written loop, because each call
also re-captures the source activations, computes the clean source and destination metrics and passes through the
general intervention code. A hand-written loop can implement the same reuse.

interpctl runs in-process here. Through the CLI and HTTP server, each call adds a few milliseconds.

### Setup

| | |
|---|---|
| model | Qwen3 architecture with random weights (seed 0): 8 layers, d_model 512, 8 heads of dimension 64, 4 KV heads, Qwen3 vocabulary of 151,669 tokens |
| input | one 128-token context, fp32 |
| machine | Apple M4 Pro (12 cores), 24 GB, macOS 15 |
| software | torch 2.15.0 (8 threads), transformers 5.22.2, nnsight 0.8.3 |
| date | 2026-11-19, before interpctl's forward pass moved onto nnsight |

### Reproduce

```bash
python scripts/bench/patch_sweep_bench.py --out docs/bench/patch_sweep_bench.json
python scripts/gen_site_data.py   # the project page reads the JSON
```

The script takes `--layers`, `--d`, `--heads`, `--tokens` and `--repeats`. Its defaults are the setup above.

## Head sweep on an A100

Timings of a full `head_sweep` on real checkpoints are in [`bench/head_sweep_a100/`](bench/head_sweep_a100/).
