#!/bin/bash
# Laptop-side control of interpctl servers on a Slurm cluster (one GPU job per named server, reached through ssh -L).
# Example only: see README.md in this directory.
#   labctl.sh start NAME [MODEL] [serve args...]   # sbatch, wait until ready, forward a local port
#   labctl.sh stop NAME                            # scancel + drop the forward
#   labctl.sh restart NAME [MODEL] [serve args...] # pick up new code
#   labctl.sh attach NAME JOBID                    # wait for an already submitted job
#   eval "$(labctl.sh env NAME)"                   # export INTERPCTL_URL and INTERPCTL_TOKEN for the CLI
# Defaults: --dtype float32 (exact enough for identities; bf16 drifts ~0.5 logit on custom attention paths).
set -eo pipefail
HOST="${INTERPCTL_SSH_HOST:?set INTERPCTL_SSH_HOST to the ssh alias of the cluster login node}"
REPO="${INTERPCTL_REMOTE_DIR:?set INTERPCTL_REMOTE_DIR to the checkout path on the cluster}"
SBATCH_FILE="${LABCTL_SBATCH:-examples/cluster/lab.sbatch}"
STATE="${XDG_CONFIG_HOME:-$HOME/.config}/interpctl"
TOKEN_FILE="${INTERPCTL_TOKEN_FILE:-$STATE/token}"
mkdir -p "$STATE"
cmd="${1:?start|stop|restart|attach|env|status}"; name="${2:?server name}"; shift 2
[[ "$name" =~ ^[a-z0-9_-]+$ ]] || { echo "name must be [a-z0-9_-]+" >&2; exit 2; }
sf="$STATE/$name.env"

stop() {
  [ -f "$sf" ] || return 0
  # shellcheck disable=SC1090
  source "$sf"
  ssh "$HOST" "scancel $JOBID" || true
  ssh -O cancel -L "$LPORT:$NODE:$RPORT" "$HOST" 2>/dev/null || true
  rm -f "$sf"
  echo "stopped $name (job $JOBID)"
}

start() {
  local model="${1:?model}"; shift || true
  local extra=("$@")
  [[ " ${extra[*]} " == *" --dtype "* ]] || extra+=(--dtype float32)
  local jid
  jid=$(ssh "$HOST" "cd $REPO && mkdir -p logs && VENV=${INTERPCTL_REMOTE_VENV:-.venv} sbatch --parsable -J interpctl-$name $SBATCH_FILE $model interpctl_runs/$name ${extra[*]}")
  echo "submitted $name: job $jid ($model ${extra[*]})" >&2
  attach "$jid"
}

attach() {
  local jid="$1" addr="" t=0 state
  while :; do
    sleep 10; t=$((t + 10))
    addr=$(ssh "$HOST" "cd $REPO && cat logs/interpctl-$jid.addr 2>/dev/null; grep -c '^interpctl server:' logs/interpctl-$name-$jid.out 2>/dev/null || true" | tr '\n' ' ')
    state=$(ssh "$HOST" "squeue -j $jid -h -o %T" || true)
    if [[ "$addr" == *:*" 1 "* || "$addr" == *:*" 1" ]]; then break; fi
    if [ -z "$state" ]; then echo "job $jid ended before ready; see $REPO/logs/interpctl-$name-$jid.err" >&2; exit 1; fi
    [ $t -ge "${LABCTL_WAIT:-1800}" ] && { echo "not ready after ${LABCTL_WAIT:-1800}s (state $state); job $jid stays queued: labctl.sh attach $name $jid" >&2; exit 1; }
  done
  local node rport lport
  node=$(echo "$addr" | awk '{print $1}' | cut -d: -f1); rport=$(echo "$addr" | awk '{print $1}' | cut -d: -f2)
  lport=$((8800 + $(printf '%s' "$name" | cksum | cut -d' ' -f1) % 1000))
  ssh -O check "$HOST" 2>/dev/null || ssh -fN "$HOST"
  ssh -O forward -L "$lport:$node:$rport" "$HOST" >/dev/null
  printf 'JOBID=%s\nNODE=%s\nRPORT=%s\nLPORT=%s\n' "$jid" "$node" "$rport" "$lport" > "$sf"
  echo "ready: $name job $jid on $node; INTERPCTL_URL=http://127.0.0.1:$lport" >&2
}

case "$cmd" in
  start) [ -f "$sf" ] && { echo "$name already running (stop or restart)" >&2; exit 1; }; start "$@" ;;
  attach) [ -f "$sf" ] && { echo "$name already attached" >&2; exit 1; }; attach "${1:?job id}" ;;
  stop) stop ;;
  restart) stop; start "$@" ;;
  env) source "$sf"; echo "export INTERPCTL_URL=http://127.0.0.1:$LPORT INTERPCTL_TOKEN=$(cat "$TOKEN_FILE")" ;;
  status) [ -f "$sf" ] && { cat "$sf"; source "$sf"; ssh "$HOST" "squeue -j $JOBID -h -o '%T %M %R'"; } || echo "no server $name" ;;
  *) echo "unknown command $cmd" >&2; exit 2 ;;
esac
