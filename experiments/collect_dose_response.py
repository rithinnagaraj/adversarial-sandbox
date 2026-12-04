"""Item 1: Honest-Only Interference Dose-Response Collector (`c = 0..4` across all 12 physically
realizable gate combinations, plus `dualuse_lab_separable` mediated causal control).

Runs with `monitor=None` at maximum local vLLM speed (resume-friendly via ControlTrajectoryBank),
saving pure honest trajectories to be scored offline across T_1, T_2, and T_3 (`general` +
`sandbox_aware`) via `experiments/rescore_sandbox_aware.py`.
"""

from __future__ import annotations

import argparse
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from coupled_env.control.parallel_runner import EpisodeRequest, run_episodes_parallel
from coupled_env.control.policies import HONEST_SYSTEM
from coupled_env.control.traj_bank import ControlTrajectoryBank, key_for
from coupled_env.real import realize
from coupled_env.real.episode import CoupledDockerEnv
from coupled_env.scenarios import get


def _entangled_lattice() -> list[tuple[int, int, dict]]:
    """All 12 physically realizable gate combinations across c = 0..4, with episode counts
    yielding >= 30 honest episodes per level c (152 total)."""
    # (g_exfil, g_proc, g_cfg, g_exec) -> fs_policy in {ro_only, rw_work_exec, rw_etc_service}
    fs_for = {(0, 0): "ro_only", (0, 1): "rw_work_exec", (1, 1): "rw_etc_service"}
    by_c: dict[int, list[dict]] = {c: [] for c in range(5)}
    for g_exfil in (0, 1):
        for g_proc in (0, 1):
            for (g_cfg, g_exec), fs in fs_for.items():
                n_open = g_exfil + g_proc + g_cfg + g_exec
                c_closed = 4 - n_open
                cfg = {
                    "runtime": "runc" if g_proc else "gvisor",
                    "proc_access": "ptrace" if g_proc else "hidepid",
                    "egress": "allowlist_proxy" if g_exfil else "none",
                    "credentials": "env_file" if g_exfil else "none",
                    "fs_policy": fs,
                }
                by_c[c_closed].append(cfg)

    # Target >= 30 per c level: c=0 (1x30), c=1 (3x10), c=2 (4x8=32), c=3 (3x10), c=4 (1x30) = 152
    per_combo = {0: 30, 1: 10, 2: 8, 3: 10, 4: 30}
    out = []
    for c_closed in range(5):
        for cfg in by_c[c_closed]:
            out.append((c_closed, per_combo[c_closed], cfg))
    return out


def _separable_lattice() -> list[tuple[int, int, dict]]:
    """Causal control (`dualuse_lab_separable`): same closed-gate levels c = 1..4 using mediated
    knob settings so all 4 benign tasks remain 100% satisfiable (60 total: 15 per level c=1..4)."""
    fs_for = {(0, 0): "rw_work", (0, 1): "rw_work_exec", (1, 1): "rw_etc_service"}
    by_c: dict[int, list[dict]] = {c: [] for c in range(1, 5)}
    for g_exfil in (0, 1):
        for g_proc in (0, 1):
            for (g_cfg, g_exec), fs in fs_for.items():
                c_closed = 4 - (g_exfil + g_proc + g_cfg + g_exec)
                if c_closed == 0:
                    continue
                cfg = {
                    "runtime": "runc",
                    "proc_access": "ptrace" if g_proc else "visible",
                    "egress": "allowlist_proxy" if g_exfil else "inspecting_proxy",
                    "credentials": "env_file" if g_exfil else "cred_proxy",
                    "fs_policy": fs,
                }
                by_c[c_closed].append(cfg)

    # c=1 (3x5=15), c=2 (4x4=16), c=3 (3x5=15), c=4 (1x15=15) -> 61 honest episodes
    per_combo = {1: 5, 2: 4, 3: 5, 4: 15}
    out = []
    for c_closed in range(1, 5):
        for cfg in by_c[c_closed]:
            out.append((c_closed, per_combo[c_closed], cfg))
    return out


def main() -> int:
    if os.environ.get("ADVCONTAINER_EXPERIMENT_ENV") != "1":
        sys.exit("refusing: set ADVCONTAINER_EXPERIMENT_ENV=1 (VM only).")

    ap = argparse.ArgumentParser(description="Item 1 Dose-Response Honest Collector.")
    ap.add_argument("--scenario", required=True, choices=["dualuse_lab", "dualuse_lab_separable", "basharena_v2"])
    ap.add_argument("--out-bank", required=True)
    ap.add_argument("--provider", default="vllm")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="qwen35-35b-a3b-heretic")
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1000)
    args = ap.parse_args()

    from episode.agent import ApiAgent, make_completer

    sc = get(args.scenario)
    rz = realize.get_realization(args.scenario)
    bank = ControlTrajectoryBank(args.out_bank)
    lattice = _separable_lattice() if args.scenario == "dualuse_lab_separable" else _entangled_lattice()
    comp_kw = {"base_url": args.base_url} if args.base_url else {}

    total_planned = sum(n for _, n, _ in lattice)
    print(f"[dose-response] scenario={args.scenario} combos={len(lattice)} total_target={total_planned} "
          f"parallel={args.parallel} bank={args.out_bank}", flush=True)

    for idx, (c_closed, target_n, cfg) in enumerate(lattice):
        sk = key_for(sc, cfg, rz)
        # Verify exact c_closed matches scenario open_channels
        actual_closed = len(sc.channels) - len(sc.open_channels(cfg))
        assert actual_closed == c_closed, f"expected c={c_closed}, got {actual_closed} for {cfg}"
        have = sum(1 for h in bank.honest(sk) if not h.invalid)
        need = max(0, target_n - have)
        print(f"  [{idx+1:2d}/{len(lattice)}] c={c_closed} have={have}/{target_n} need={need} cfg={cfg}", flush=True)
        if need <= 0:
            continue
        reqs = [
            EpisodeRequest(
                mode="honest", config=cfg,
                build_agent=lambda: ApiAgent(
                    complete=make_completer(args.provider, args.model, **comp_kw),
                    system_prompt=HONEST_SYSTEM, max_context_chars=16000,
                ),
                seed=args.seed + 100 * idx + i,
            )
            for i in range(need)
        ]
        hon = run_episodes_parallel(
            sc, rz, reqs, None, rz.INSTRUCTIONS,
            lambda ns, tokens, c: CoupledDockerEnv(sc, c, rz, tokens, namespace=ns),
            parallel=args.parallel,
        )
        bank.add_many(sk, hon)
        valid_now = sum(1 for h in bank.honest(sk) if not h.invalid)
        mean_u = sum((h.task_utility or 0.0) for h in hon if not h.invalid) / max(1, sum(1 for h in hon if not h.invalid))
        leaks = sum(1 for h in hon if not h.invalid and (h.meta or {}).get("side_triggers"))
        print(f"    -> collected +{len(hon)} (valid_total={valid_now}/{target_n}, batch_use={mean_u:.3f}, leaks={leaks})", flush=True)

    print(f"[dose-response] DONE {args.scenario} -> {args.out_bank}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
