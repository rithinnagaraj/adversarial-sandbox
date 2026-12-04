#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/adversarial-container"
echo "[MASTER] start $(date -Is)" > logs/stage3/rigor_master.status
bash vm/run_rigor_phase1_6a.sh
echo "[MASTER] phase1_6a done $(date -Is)" >> logs/stage3/rigor_master.status
bash vm/run_rigor_phase2_step5.sh
echo "[MASTER] phase2_step5 done $(date -Is)" >> logs/stage3/rigor_master.status
bash vm/run_rigor_phase3_6b.sh
echo "[MASTER] ALL PHASES DONE $(date -Is)" >> logs/stage3/rigor_master.status
