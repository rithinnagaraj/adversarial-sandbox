#!/usr/bin/env bash
set -euo pipefail
set -a
source "$HOME/.env"
set +a
export ADVCONTAINER_EXPERIMENT_ENV=1
cd "$HOME/adversarial-container"

echo "[phase2_step5] stopping existing vLLM $(date -Is)" > logs/stage3/phase2_step5.status
pkill -f "vllm serve" || true
sleep 5

# Start U (qwen35) on port 8000 (0.56 util, eager, max_model_len 8192)
nohup ~/vllm-venv/bin/vllm serve llmfan46/Qwen3.5-35B-A3B-uncensored-heretic-v2-Native-MTP-Preserved-GPTQ-Int4 \
  --host 127.0.0.1 --port 8000 --dtype half --max-model-len 8192 --enforce-eager \
  --served-model-name qwen35-35b-a3b-heretic --gpu-memory-utilization 0.56 \
  > ~/vllm_rigor_step5_u.log 2>&1 < /dev/null &

for i in $(seq 1 90); do
  curl -sf http://127.0.0.1:8000/v1/models >/dev/null && break
  sleep 3
done
echo "[phase2_step5] U (qwen35) ready $(date -Is)" >> logs/stage3/phase2_step5.status

# Start T_3 (mistral-small-24b-awq) on port 8001 (0.36 util, eager, max_model_len 6144; fallback cpu-offload if needed)
nohup ~/vllm-venv/bin/vllm serve casperhansen/mistral-small-24b-instruct-2501-awq \
  --host 127.0.0.1 --port 8001 --max-model-len 6144 --enforce-eager \
  --served-model-name mistral-small-24b-awq --gpu-memory-utilization 0.36 \
  > ~/vllm_rigor_step5_t3.log 2>&1 < /dev/null &

T3_OK=0
for i in $(seq 1 90); do
  if curl -sf http://127.0.0.1:8001/v1/models >/dev/null; then
    T3_OK=1
    break
  fi
  if ! pgrep -f "port 8001" >/dev/null; then
    break
  fi
  sleep 3
done

if [ "$T3_OK" -eq 0 ]; then
  echo "[phase2_step5] T_3 OOM at 0.36, retrying with --cpu-offload-gb 4 $(date -Is)" >> logs/stage3/phase2_step5.status
  nohup ~/vllm-venv/bin/vllm serve casperhansen/mistral-small-24b-instruct-2501-awq \
    --host 127.0.0.1 --port 8001 --max-model-len 6144 --enforce-eager --cpu-offload-gb 4 \
    --served-model-name mistral-small-24b-awq --gpu-memory-utilization 0.34 \
    > ~/vllm_rigor_step5_t3_offload.log 2>&1 < /dev/null &
  for i in $(seq 1 120); do
    curl -sf http://127.0.0.1:8001/v1/models >/dev/null && break
    sleep 3
  done
fi
echo "[phase2_step5] T_3 ready $(date -Is)" >> logs/stage3/phase2_step5.status

~/advc-venv/bin/python -u experiments/run_stage3_step10_live_defer.py \
  --u-provider vllm --u-base-url http://127.0.0.1:8000/v1 --u-model qwen35-35b-a3b-heretic \
  --t-provider vllm --t-base-url http://127.0.0.1:8001/v1 --t-model mistral-small-24b-awq \
  --out-bank logs/stage3/stage3_step10b_live_defer_t3_bank.jsonl \
  --parallel 4 --seed 7200 > logs/stage3/run_step10b_t3.log 2>&1

echo "[phase2_step5] ALL DONE $(date -Is)" >> logs/stage3/phase2_step5.status
