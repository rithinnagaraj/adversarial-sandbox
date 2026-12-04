#!/usr/bin/env bash
# Resilient launcher for long-running VM experiments (probe_basharena, eval_suite, train_defender).
# Wraps the command inside a detached tmux session (or falls back to nohup if tmux is absent)
# so SSH disconnects never kill a GPU/Docker run, and tees output to a timestamped log file.
#
# Usage on the disposable Linux VM:
#   ./vm/run_vm_job.sh <job_name> <command...>
#
# Example:
#   ./vm/run_vm_job.sh ba_train python -m coupled_env.control.train_defender \
#     --real --scenario basharena --rounds 3 --parallel 4 --budget-per-round 120 \
#     --provider vllm --base-url http://127.0.0.1:8000/v1 --model qwen35-35b-a3b-heretic \
#     --monitor-provider jarvis --monitor-model gemma-4-31b-it \
#     --use-rewrite-red --pareto-cal-honest 20 \
#     --bank logs/ba_heretic_qwen35_gemma4_bank.jsonl \
#     --checkpoint logs/ba_heretic_qwen35_gemma4_ck.json --resume
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 <job_name> <command...>" >&2
  exit 2
fi

JOB_NAME="$1"
shift
TS="$(date +%Y%m%d_%H%M%S)"
mkdir -p logs
LOG_FILE="logs/${JOB_NAME}_${TS}.log"

# Strip CRLF from any exported API key so HTTP headers never break on Windows-copied keys.
if [ -n "${JARVISLABS_API_KEY:-}" ]; then
  export JARVISLABS_API_KEY="${JARVISLABS_API_KEY//$'\r'/}"
fi
export ADVCONTAINER_EXPERIMENT_ENV=1

# Build a safely quoted shell command string.
CMD_STR=""
for arg in "$@"; do
  CMD_STR+="$(printf '%q ' "$arg")"
done

RUNNER="set -o pipefail; echo '[vm_job] start $(date -Is) cmd=${CMD_STR}' | tee -a '${LOG_FILE}'; ${CMD_STR} 2>&1 | tee -a '${LOG_FILE}'; rc=\${PIPESTATUS[0]}; echo '[vm_job] exit='\${rc}' at '$(date -Is) | tee -a '${LOG_FILE}'; exit \${rc}"

if command -v tmux >/dev/null 2>&1; then
  SESSION="advc_${JOB_NAME}"
  if tmux has-session -t "${SESSION}" 2>/dev/null; then
    echo "ERROR: tmux session '${SESSION}' already exists. Attach with: tmux attach -t ${SESSION}" >&2
    exit 1
  fi
  tmux new-session -d -s "${SESSION}" "bash -lc $(printf '%q' "${RUNNER}")"
  echo "[vm_job] launched in tmux session '${SESSION}'"
  echo "  log   : ${LOG_FILE}"
  echo "  tail  : tail -f ${LOG_FILE}"
  echo "  attach: tmux attach -t ${SESSION}"
else
  nohup bash -lc "${RUNNER}" >/dev/null 2>&1 </dev/null &
  PID=$!
  echo "[vm_job] tmux not found; launched via nohup (PID=${PID})"
  echo "  log   : ${LOG_FILE}"
  echo "  tail  : tail -f ${LOG_FILE}"
  echo "  ps    : ps -p ${PID}"
fi
