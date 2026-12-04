#!/usr/bin/env bash
set -euo pipefail
set -a
source "$HOME/.env"
set +a
export ADVCONTAINER_EXPERIMENT_ENV=1
cd "$HOME/adversarial-container"

echo "[rescore_6b] start $(date -Is)" > logs/stage3/rescore_6b.status
~/advc-venv/bin/python -u experiments/run_rigor_step6b_utest.py --rescore-only \
  --out-bank logs/stage3/stage3_rigor_utest_topup_bank.jsonl \
  --rescore-provider jarvis --rescore-model gemma-4-31b-it \
  --rescore-out logs/stage3/stage3_rigor_utest_topup_t1_gemma4_gen.jsonl \
  >> logs/stage3/run_6b_rescore_t1_gen.log 2>&1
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
echo "[rescore_6b] T1/T2 done $(date -Is)" >> logs/stage3/rescore_6b.status

for i in $(seq 1 60); do
  curl -sf http://127.0.0.1:8000/v1/models >/dev/null && break
  sleep 2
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
echo "[rescore_6b] ALL DONE $(date -Is)" >> logs/stage3/rescore_6b.status
