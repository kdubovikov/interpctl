#!/bin/bash
# Support matrix on real checkpoints (example; adapt to your cluster): the support harness in-process on one GPU. With
# HF_HUB_OFFLINE=1 only checkpoints already in the HF cache are used (an uncached model is recorded as a load error).
#   sbatch examples/cluster/support.sbatch
# Output: interpctl_runs/support_real/<jobid>/real_<model>.json -> copy into docs/bench/support/, then
#   python scripts/gen_support_matrix.py
#SBATCH -J interpctl-support
#SBATCH --gres gpu:1
#SBATCH -c 8
#SBATCH --mem 120G
#SBATCH --time 03:00:00
#SBATCH --output logs/%x-%j.out
#SBATCH --error logs/%x-%j.err
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the checkout root}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1  # set HF_HOME to your cluster's model cache
export LAB_ALLOW_UNLOADED='attn[.]D$'  # the m-a-p GDN checkpoints' unused all-zero attn.D
export TMPDIR=${TMPDIR:-/tmp}/interpctl_sup_$SLURM_JOB_ID; export TRITON_CACHE_DIR=$TMPDIR/triton TORCHINDUCTOR_CACHE_DIR=$TMPDIR/inductor
mkdir -p "$TRITON_CACHE_DIR"; trap 'rm -rf "$TMPDIR"' EXIT
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=interpctl_runs/support_real/$SLURM_JOB_ID
echo "job=$SLURM_JOB_ID node=$(hostname) start=$(date -Is)"; nvidia-smi -L || true
"${VENV:-.venv}"/bin/python scripts/support_real.py --out "$OUT" ${HF_MODELS:-Qwen/Qwen3-1.7B google/gemma-2-2b-it \
  meta-llama/Llama-3.2-1B-Instruct AntonV/mamba2-1.3b-hf Qwen/Qwen3.5-0.8B}
# fla models need an environment with the `fla` extra (and CUDA):
[ -n "${FLA_VENV:-}" ] && "$FLA_VENV"/bin/python scripts/support_real.py --out "$OUT" ${FLA_MODELS:-mock-fla-delta mock-fla-gdn \
  mock-fla-rwkv7 mock-fla-transformer fla-hub/delta_net-1.3B-100B m-a-p/1.3B-100B-GatedDeltaNet-pure fla-hub/rwkv7-1.47B-pile}
ls -la "$OUT"; echo "end=$(date -Is)"
