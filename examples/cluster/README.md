# Example: running the server on a Slurm GPU cluster

This directory is **one site's setup**, generalised: a Slurm job that serves a model on a compute node, plus a laptop-side
script that submits it, waits for it, and forwards a local port over SSH. Nothing in the package depends on it. Adapt the
`#SBATCH` lines (partition, memory, time), the environment activation and the cache paths to your cluster.

The pattern:

1. Code reaches the cluster by your usual means (git pull, rsync, a file-sync tool). The scripts assume the checkout
   path in `$INTERPCTL_REMOTE_DIR` and a virtual environment with `interpctl` installed (`$INTERPCTL_REMOTE_VENV`).
2. `lab.sbatch` runs `interpctl serve` on the node. Compute nodes are usually reachable only from the login node, so the
   server binds the node's address (`--host 0.0.0.0`) and **a token is mandatory**: the job reads it from
   `~/.config/interpctl/token` on the cluster (mode 600; create it once with `python -c "import secrets;print(secrets.token_urlsafe(32))"`).
3. `labctl.sh start NAME MODEL` on the laptop submits the job, waits until the server prints its ready line, and opens
   `ssh -L` from a local port to the node. `eval "$(labctl.sh env NAME)"` exports `INTERPCTL_URL` and `INTERPCTL_TOKEN`
   for the CLI (keep the same token in the laptop's `~/.config/interpctl/token`). Always `labctl.sh stop NAME` when done.
4. `support.sbatch` runs the support harness on real checkpoints (`scripts/support_real.py`); copy the resulting
   `real_*.json` into `docs/bench/support/` and run `python scripts/gen_support_matrix.py`.

Environment variables used by `labctl.sh`: `INTERPCTL_SSH_HOST` (ssh alias of the login node, required),
`INTERPCTL_REMOTE_DIR` (checkout on the cluster, required), `INTERPCTL_REMOTE_VENV` (default `.venv`),
`LABCTL_SBATCH` (default `examples/cluster/lab.sbatch`), `LABCTL_WAIT` (seconds, default 1800).
