# Recorded runs

Every number in the docs and on the project page comes from a file in this folder. The generators in `scripts/` read
these files, so a figure changes only when a recorded run changes.

| path | contents | written by | read by |
|---|---|---|---|
| `support/mock_<family>.json` | support-harness results on the tiny model of each CPU family | `scripts/gen_support_matrix.py --run` | `scripts/gen_support_matrix.py`, `tests/test_lab_support.py` |
| `support/real_<model>.json` | support-harness results from the GPU job: real checkpoints and the tiny fla models (`real_mock-fla-*.json`) | `scripts/support_real.py` | `scripts/gen_support_matrix.py` |
| `patch_sweep_bench.json` | laptop CPU head-sweep benchmark ([benchmarks](../benchmarks.md)) | `scripts/bench/patch_sweep_bench.py` | `scripts/gen_site_data.py` |
| `head_sweep_a100/` | A100 head-sweep timings on real checkpoints | `scripts/bench_head_sweep_a100.py` | its own readme |
| `cases/qwen3_1.7b/` | the project page's worked example on Qwen3-1.7B: patching, head sweep, lens, steering, a gated weight edit and a pre-registered claim | `scripts/site_cases.sh qwen` | `scripts/gen_site_data.py` |
| `cases/mamba2_1.3b/` | the recurrent-model walkthrough on Mamba2-1.3B | `scripts/site_cases.sh mamba` | `scripts/gen_site_data.py` |
| `cases/qwen3_0.6b_diff/` | the fine-tune diff from Qwen3-0.6B-Base to Qwen3-0.6B | `scripts/site_cases.sh diff` | `scripts/gen_site_data.py` |
| `cases/games_qwen3_8b/` | the grid-game experiments on Qwen3-8B (`site/games.html`) | `scripts/games/` against a running server | `scripts/gen_games_data.py` |
| `cases/games_lstsq/` | closed-form `edit_lstsq` edits that teach the coin game to Gemma-2-2B-it (`g2b`), Qwen3-1.7B (`q17`) and Qwen3-4B (`q4b`) | interactive runs against a server | `scripts/gen_games_data.py` |

The `support/` files are named after the column or Hugging Face model id they hold, with `/` replaced by `_`.

## Re-record

```bash
python scripts/gen_support_matrix.py --run          # tiny models on CPU -> support/mock_*.json, then docs/support_matrix.md
python scripts/support_real.py --out DIR MODEL ...  # on a GPU machine; copy DIR/real_*.json into support/
python scripts/gen_support_matrix.py                # re-render after copying GPU results in
scripts/site_cases.sh qwen docs/bench/cases/qwen3_1.7b   # against `interpctl serve --model Qwen/Qwen3-1.7B --dtype float32`
python scripts/gen_site_data.py                     # site/data.js
python scripts/gen_games_data.py                    # site/games-data.js
```

`scripts/site_cases.sh` lists the server command for each case. Results can contain absolute paths (the server's
workdir, the Hugging Face cache), so rewrite them before committing.

`scripts/support_diff.py` re-runs the harness on the CPU families and lists every op whose status differs from
`support/mock_*.json`. `scripts/support_json_diff.py` compares every field, and `scripts/support_real_diff.py` compares a
new GPU run with `support/real_*.json` and counts regressions.
