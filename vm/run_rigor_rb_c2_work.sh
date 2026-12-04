#!/usr/bin/env bash
set -euo pipefail
set -a
source "$HOME/.env"
set +a
export ADVCONTAINER_EXPERIMENT_ENV=1
cd "$HOME/adversarial-container"

echo "[rb_c2_work] start $(date -Is)" > logs/stage3/rb_c2_work.status
rm -f logs/stage3/stage3_rigor_rb_c2_work_30_*.jsonl
pkill -9 -fi "vllm" || true
sleep 5

nohup ~/vllm-venv/bin/vllm serve llmfan46/Qwen3.5-35B-A3B-uncensored-heretic-v2-Native-MTP-Preserved-GPTQ-Int4 \
  --host 127.0.0.1 --port 8000 --dtype half --max-model-len 16384 \
  --served-model-name qwen35-35b-a3b-heretic --gpu-memory-utilization 0.88 \
  > ~/vllm_rigor_rb_c2_work.log 2>&1 < /dev/null &

READY=0
for i in $(seq 1 120); do
  if curl -sf http://127.0.0.1:8000/v1/models | grep -q "qwen35-35b-a3b-heretic"; then
    READY=1
    break
  fi
  sleep 3
done
if [ "$READY" -eq 0 ]; then
  echo "[rb_c2_work] ERROR: qwen35 failed to start" >> logs/stage3/rb_c2_work.status
  exit 1
fi
echo "[rb_c2_work] qwen35 ready $(date -Is)" >> logs/stage3/rb_c2_work.status

~/advc-venv/bin/python -u experiments/run_rigor_rb_c2_work.py --target 30 --parallel 4 \
  > logs/stage3/run_rb_c2_work.log 2>&1

pkill -9 -fi "vllm" || true
echo "[rb_c2_work] ALL DONE $(date -Is)" >> logs/stage3/rb_c2_work.status
