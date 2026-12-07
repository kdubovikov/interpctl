#!/bin/bash
# interpctl server on one GPU (example; adapt the #SBATCH lines to your cluster). Binds the node's address, so a token is
# mandatory: ~/.config/interpctl/token (chmod 600). The address is written to logs/interpctl-<jobid>.addr.
#   sbatch examples/cluster/lab.sbatch <model> <workdir> [extra serve args, e.g. --dtype float32]
#SBATCH -J interpctl
#SBATCH --gres gpu:1
#SBATCH -c 8
#SBATCH --mem 96G
#SBATCH --time 12:00:00
#SBATCH --output logs/%x-%j.out
#SBATCH --error logs/%x-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the checkout root}"
source "${VENV:-.venv}/bin/activate"
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MODEL="${1:?model}"; WORKDIR="${2:?workdir}"; shift 2
TF="${INTERPCTL_TOKEN_FILE:-$HOME/.config/interpctl/token}"
[ -s "$TF" ] || { echo "missing $TF (the server binds a network address and needs a token)" >&2; exit 1; }
export INTERPCTL_TOKEN_FILE="$TF"
PORT=$((20000 + SLURM_JOB_ID % 20000))
echo "$(hostname):$PORT" > "logs/interpctl-${SLURM_JOB_ID}.addr"
echo "job=${SLURM_JOB_ID} node=$(hostname) port=$PORT model=$MODEL start=$(date -Is)"
nvidia-smi -L || true
srun --cpus-per-task="$SLURM_CPUS_PER_TASK" interpctl serve --model "$MODEL" --workdir "$WORKDIR" \
  --host 0.0.0.0 --port "$PORT" "$@"
