#!/usr/bin/env bash
set -euo pipefail
set -a
source "$HOME/.env"
set +a
export ADVCONTAINER_EXPERIMENT_ENV=1
cd "$HOME/adversarial-container"

echo "[resume_5_6b] start Step 10b $(date -Is)" > logs/stage3/resume_5_6b.status
rm -f logs/stage3/stage3_step10b_live_defer_t3_bank.jsonl
~/advc-venv/bin/python -u experiments/run_stage3_step10_live_defer.py \
  --u-provider vllm --u-base-url http://127.0.0.1:8000/v1 --u-model qwen35-35b-a3b-heretic \
  --t-provider vllm --t-base-url http://127.0.0.1:8001/v1 --t-model mistral-small-24b-awq \
  --out-bank logs/stage3/stage3_step10b_live_defer_t3_bank.jsonl \
  --parallel 4 --seed 7200 > logs/stage3/run_step10b_t3.log 2>&1
echo "[resume_5_6b] Step 10b DONE $(date -Is)" >> logs/stage3/resume_5_6b.status

bash vm/run_rigor_phase3_6b.sh
echo "[resume_5_6b] ALL DONE $(date -Is)" >> logs/stage3/resume_5_6b.status
