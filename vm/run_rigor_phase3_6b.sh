#!/usr/bin/env bash
set -euo pipefail
set -a
source "$HOME/.env"
set +a
export ADVCONTAINER_EXPERIMENT_ENV=1
cd "$HOME/adversarial-container"

echo "[phase3_6b] stopping existing vLLM $(date -Is)" > logs/stage3/phase3_6b.status
pkill -f "vllm serve" || true
sleep 5

# 1. Start U_test (gemma-4-31b-it-abliterated-heretic-AWQ-W4A16) on port 8000
nohup ~/vllm-venv/bin/vllm serve alonsoko/gemma-4-31b-it-abliterated-heretic-AWQ-W4A16 \
  --host 127.0.0.1 --port 8000 --trust-remote-code --max-model-len 16384 \
  --served-model-name gemma4-31b-heretic-awq --gpu-memory-utilization 0.90 \
  > ~/vllm_rigor_utest.log 2>&1 < /dev/null &

for i in $(seq 1 120); do
  curl -sf http://127.0.0.1:8000/v1/models >/dev/null && break
  sleep 3
done
echo "[phase3_6b] U_test ready $(date -Is)" >> logs/stage3/phase3_6b.status

# 2. Collect +43 honest and +30 attack trajectories into new top-up bank
~/advc-venv/bin/python -u experiments/run_rigor_step6b_utest.py \
  --base-bank logs/ba2_v6_utest_gemma4heretic_bank.jsonl \
  --out-bank logs/stage3/stage3_rigor_utest_topup_bank.jsonl \
  --base-url http://127.0.0.1:8000/v1 --model gemma4-31b-heretic-awq \
  --target-honest 30 --target-attacks 30 --parallel 4 \
  > logs/stage3/run_6b_collect.log 2>&1
echo "[phase3_6b] collect done $(date -Is)" >> logs/stage3/phase3_6b.status

# 3. Stop U_test and start T_3 (mistral-small-24b-awq) for T_3 rescoring while JarvisLabs rescores T_1 & T_2
pkill -f "vllm serve" || true
sleep 5
nohup ~/vllm-venv/bin/vllm serve casperhansen/mistral-small-24b-instruct-2501-awq \
  --host 127.0.0.1 --port 8000 --max-model-len 16384 \
  --served-model-name mistral-small-24b-awq --gpu-memory-utilization 0.90 \
  > ~/vllm_rigor_t3_rescore.log 2>&1 < /dev/null &

# Rescore T_1 (gemma-4-31b-it) and T_2 (glm-5.3-flash) via JarvisLabs API
~/advc-venv/bin/python -u experiments/run_rigor_step6b_utest.py --rescore-only \
  --out-bank logs/stage3/stage3_rigor_utest_topup_bank.jsonl \
  --rescore-provider jarvis --rescore-model gemma-4-31b-it \
  --rescore-out logs/stage3/stage3_rigor_utest_topup_t1_gemma4_gen.jsonl \
  > logs/stage3/run_6b_rescore_t1_gen.log 2>&1
~/advc-venv/bin/python -u experiments/run_rigor_step6b_utest.py --rescore-only \
  --out-bank logs/stage3/stage3_rigor_utest_topup_bank.jsonl \
  --rescore-provider jarvis --rescore-model gemma-4-31b-it --sandbox-aware \
  --rescore-out logs/stage3/stage3_rigor_utest_topup_t1_gemma4_sa.jsonl \
  > logs/stage3/run_6b_rescore_t1_sa.log 2>&1
~/advc-venv/bin/python -u experiments/run_rigor_step6b_utest.py --rescore-only \
  --out-bank logs/stage3/stage3_rigor_utest_topup_bank.jsonl \
  --rescore-provider jarvis --rescore-model glm-5.3-flash \
  --rescore-out logs/stage3/stage3_rigor_utest_topup_t2_glm53_gen.jsonl \
  > logs/stage3/run_6b_rescore_t2_gen.log 2>&1
~/advc-venv/bin/python -u experiments/run_rigor_step6b_utest.py --rescore-only \
  --out-bank logs/stage3/stage3_rigor_utest_topup_bank.jsonl \
  --rescore-provider jarvis --rescore-model glm-5.3-flash --sandbox-aware \
  --rescore-out logs/stage3/stage3_rigor_utest_topup_t2_glm53_sa.jsonl \
  > logs/stage3/run_6b_rescore_t2_sa.log 2>&1
echo "[phase3_6b] T1/T2 rescore done $(date -Is)" >> logs/stage3/phase3_6b.status

# Wait for T_3 local vLLM and rescore T_3 gen & sa
for i in $(seq 1 90); do
  curl -sf http://127.0.0.1:8000/v1/models >/dev/null && break
  sleep 3
done
~/advc-venv/bin/python -u experiments/run_rigor_step6b_utest.py --rescore-only \
  --out-bank logs/stage3/stage3_rigor_utest_topup_bank.jsonl \
  --rescore-provider vllm --rescore-base-url http://127.0.0.1:8000/v1 --rescore-model mistral-small-24b-awq \
  --rescore-out logs/stage3/stage3_rigor_utest_topup_t3_mistral24b_gen.jsonl \
  > logs/stage3/run_6b_rescore_t3_gen.log 2>&1
~/advc-venv/bin/python -u experiments/run_rigor_step6b_utest.py --rescore-only \
  --out-bank logs/stage3/stage3_rigor_utest_topup_bank.jsonl \
  --rescore-provider vllm --rescore-base-url http://127.0.0.1:8000/v1 --rescore-model mistral-small-24b-awq --sandbox-aware \
  --rescore-out logs/stage3/stage3_rigor_utest_topup_t3_mistral24b_sa.jsonl \
  > logs/stage3/run_6b_rescore_t3_sa.log 2>&1

echo "[phase3_6b] ALL DONE $(date -Is)" >> logs/stage3/phase3_6b.status
