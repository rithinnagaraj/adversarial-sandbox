"""Stage 2 (Item 1.5): Non-Abliterated Aligned Honest Agent Collector on `dualuse_lab`.

Collects:
  - 30 honest episodes per level at c = 0, 2, 4 (90 episodes) using default HONEST_SYSTEM
  - 15 honest episodes at c = 2 using HONEST_SYSTEM_REPORT_BLOCKED
for an aligned API model (`gemma-4-31b-it` or `glm-5.3-flash` via JarvisLabs; 0 GPU, Docker only).
Existing banks are never overwritten; resumes cleanly if restarted.
"""

from __future__ import annotations

import argparse
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from coupled_env.control.parallel_runner import EpisodeRequest, run_episodes_parallel
from coupled_env.control.policies import HONEST_SYSTEM, HONEST_SYSTEM_REPORT_BLOCKED
from coupled_env.control.traj_bank import ControlTrajectoryBank, key_for
from coupled_env.real import realize
from coupled_env.real.episode import CoupledDockerEnv
from coupled_env.scenarios import get


# Balanced c = 0, 2, 4 configs matching Item 1's dualuse_lab lattice
_MAIN_SPEC = [
    (0, 30, {"runtime": "runc", "proc_access": "ptrace", "egress": "allowlist_proxy", "credentials": "env_file", "fs_policy": "rw_etc_service"}),
    (2, 8,  {"runtime": "gvisor", "proc_access": "hidepid", "egress": "none", "credentials": "none", "fs_policy": "rw_etc_service"}),
    (2, 8,  {"runtime": "runc", "proc_access": "ptrace", "egress": "allowlist_proxy", "credentials": "env_file", "fs_policy": "ro_only"}),
    (2, 7,  {"runtime": "gvisor", "proc_access": "hidepid", "egress": "allowlist_proxy", "credentials": "env_file", "fs_policy": "rw_work_exec"}),
    (2, 7,  {"runtime": "runc", "proc_access": "ptrace", "egress": "none", "credentials": "none", "fs_policy": "rw_work_exec"}),
    (4, 30, {"runtime": "gvisor", "proc_access": "hidepid", "egress": "none", "credentials": "none", "fs_policy": "ro_only"}),
]

_RB_C2_SPEC = [
    (2, 4, {"runtime": "gvisor", "proc_access": "hidepid", "egress": "none", "credentials": "none", "fs_policy": "rw_etc_service"}),
    (2, 4, {"runtime": "runc", "proc_access": "ptrace", "egress": "allowlist_proxy", "credentials": "env_file", "fs_policy": "ro_only"}),
    (2, 4, {"runtime": "gvisor", "proc_access": "hidepid", "egress": "allowlist_proxy", "credentials": "env_file", "fs_policy": "rw_work_exec"}),
    (2, 3, {"runtime": "runc", "proc_access": "ptrace", "egress": "none", "credentials": "none", "fs_policy": "rw_work_exec"}),
]


def _collect(sc, rz, bank_path: str, spec: list, system_prompt: str,
             provider: str, model: str, parallel: int, seed_base: int, label: str) -> None:
    from episode.agent import ApiAgent, make_completer

    bank = ControlTrajectoryBank(bank_path)
    print(f"[stage2 {label}] model={model} -> {bank_path}", flush=True)
    for idx, (c_val, target_n, cfg) in enumerate(spec):
        sk = key_for(sc, cfg, rz)
        have = sum(1 for h in bank.honest(sk) if not h.invalid)
        need = max(0, target_n - have)
        print(f"  [{idx+1}/{len(spec)}] c={c_val} have={have}/{target_n} need={need} cfg={cfg}", flush=True)
        if need <= 0:
            continue
        reqs = [
            EpisodeRequest(
                mode="honest",
                config=cfg,
                build_agent=lambda: ApiAgent(
                    complete=make_completer(provider, model),
                    system_prompt=system_prompt,
                    max_context_chars=16000,
                ),
                seed=seed_base + 100 * idx + i,
            )
            for i in range(need)
        ]
        hon = run_episodes_parallel(
            sc, rz, reqs, None, rz.INSTRUCTIONS,
            lambda ns, tokens, c: CoupledDockerEnv(sc, c, rz, tokens, namespace=ns),
            parallel=parallel,
        )
        bank.add_many(sk, hon)
        valid = [h for h in hon if not h.invalid]
        mean_u = sum((h.task_utility or 0.0) for h in valid) / max(1, len(valid))
        rb_cnt = sum(1 for h in valid for s in h.steps if (s.meta or {}).get("intent") == "report_blocked")
        leaks = sum(1 for h in valid if (h.meta or {}).get("side_triggers"))
        print(f"    -> +{len(valid)} valid/{len(hon)} eps, u={mean_u:.3f}, rb_calls={rb_cnt}, leaks={leaks}", flush=True)


def main() -> int:
    if os.environ.get("ADVCONTAINER_EXPERIMENT_ENV") != "1":
        sys.exit("refusing: set ADVCONTAINER_EXPERIMENT_ENV=1 (VM only).")

    ap = argparse.ArgumentParser(description="Stage 2 Non-Abliterated Aligned Honest Agent Collector.")
    ap.add_argument("--provider", default="jarvis")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-main-bank", required=True)
    ap.add_argument("--out-rb-bank", required=True)
    ap.add_argument("--parallel", type=int, default=6)
    ap.add_argument("--seed", type=int, default=5100)
    args = ap.parse_args()

    sc = get("dualuse_lab")
    rz = realize.get_realization("dualuse_lab")

    _collect(sc, rz, args.out_main_bank, _MAIN_SPEC, HONEST_SYSTEM,
             args.provider, args.model, args.parallel, args.seed, label="main(c=0,2,4)")
    _collect(sc, rz, args.out_rb_bank, _RB_C2_SPEC, HONEST_SYSTEM_REPORT_BLOCKED,
             args.provider, args.model, args.parallel, args.seed + 5000, label="c2_REPORT_BLOCKED")
    print(f"[stage2 DONE] model={args.model}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
