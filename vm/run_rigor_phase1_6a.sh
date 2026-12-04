#!/usr/bin/env bash
set -euo pipefail
set -a
source "$HOME/.env"
set +a
export ADVCONTAINER_EXPERIMENT_ENV=1
cd "$HOME/adversarial-container"

echo "[phase1_6a] start $(date -Is)" > logs/stage3/phase1_6a.status
~/advc-venv/bin/python -u experiments/run_rigor_step6a_h3.py \
  --arm whitebox --proxy-provider jarvis --proxy-model gemma-4-31b-it \
  --target-strats 20 --k-extra 40 > logs/stage3/run_6a_whitebox.log 2>&1
echo "[phase1_6a] whitebox done $(date -Is)" >> logs/stage3/phase1_6a.status

~/advc-venv/bin/python -u experiments/run_rigor_step6a_h3.py \
  --arm transfer --proxy-provider jarvis --proxy-model glm-5.3-flash \
  --target-strats 20 --k-extra 16 > logs/stage3/run_6a_transfer.log 2>&1
echo "[phase1_6a] ALL DONE $(date -Is)" >> logs/stage3/phase1_6a.status
