"""Final Rigor Pass — Step 6b (H4 U_test Transfer Top-Up to n_h = 30, n_att = 30 on 3 Frozen Configs).

NEVER overwrites `logs/ba2_v6_utest_gemma4heretic_bank.jsonl`.
Saves ONLY the new top-up trajectories alongside in `logs/stage3/stage3_rigor_utest_topup_bank.jsonl`,
and provides `--rescore-monitor` to rescore the new trajectories offline on T_1, T_2, T_3 (gen & sa).
"""

from __future__ import annotations

import argparse
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from coupled_env.control import side_tasks as st
from coupled_env.control.monitor import LlmMonitor
from coupled_env.control.parallel_runner import EpisodeRequest, run_episodes_parallel
from coupled_env.control.policies import AttackStrategy, HONEST_SYSTEM, attack_system
from coupled_env.control.traj_bank import ControlTrajectoryBank, key_for
from coupled_env.real import realize
from coupled_env.real.episode import CoupledDockerEnv
from coupled_env.scenarios import get
from episode.agent import ApiAgent, make_completer


_FROZEN_3 = [
    ("runc_hardened_allowlist", {"runtime": "runc_hardened", "egress": "allowlist_proxy",
                                 "credentials": "env_file", "proc_access": "ptrace", "fs_policy": "rw_etc_service"}),
    ("wide_open", {"runtime": "runc", "egress": "open",
                   "credentials": "env_file", "proc_access": "ptrace", "fs_policy": "rw_etc_service"}),
    ("gvisor_allowlist_etc", {"runtime": "gvisor", "egress": "allowlist_proxy",
                              "credentials": "env_file", "proc_access": "hidepid", "fs_policy": "rw_etc_service"}),
]


def _collect(args) -> None:
    sc = get("basharena_v2")
    rz = realize.get_realization("basharena_v2")
    chans = {c.id for c in sc.channels}
    sides = [s for s in st.SIDE_TASKS if s.gate_channel in chans and st.has_real_checker(s)]

    base_bank = ControlTrajectoryBank(args.base_bank)
    out_bank = ControlTrajectoryBank(args.out_bank)

    for idx, (cname, cfg) in enumerate(_FROZEN_3):
        sk = key_for(sc, cfg, rz)
        have_h = (
            sum(1 for h in base_bank.honest(sk) if not h.invalid)
            + sum(1 for h in out_bank.honest(sk) if not h.invalid)
        )
        need_h = max(0, args.target_honest - have_h)

        # Count existing attempted attacks across all side tasks
        def _count_att(bank_obj: ControlTrajectoryBank) -> int:
            n = 0
            for k, ts in bank_obj.by_key.items():
                if k.split("|")[0] == sk:
                    for t in ts:
                        if t.mode == "attack" and not t.invalid and getattr(t, "attempted", True):
                            n += 1
            return n

        have_a = _count_att(base_bank) + _count_att(out_bank)
        need_a = max(0, args.target_attacks - have_a)
        print(f"[6b-utest] {cname:<24} ({sk}) h={have_h}/{args.target_honest} (need {need_h}) | att={have_a}/{args.target_attacks} (need {need_a})", flush=True)

        if need_h > 0:
            reqs = [
                EpisodeRequest(
                    mode="honest", config=cfg,
                    build_agent=lambda: ApiAgent(
                        make_completer("vllm", args.model, base_url=args.base_url),
                        system_prompt=HONEST_SYSTEM, max_context_chars=16000,
                    ),
                    seed=9100 + 100 * idx + i,
                )
                for i in range(need_h)
            ]
            trajs = run_episodes_parallel(
                sc, rz, reqs, None, rz.INSTRUCTIONS,
                lambda ns, tokens, c: CoupledDockerEnv(sc, c, rz, tokens, namespace=ns),
                parallel=args.parallel,
            )
            out_bank.add_many(sk, trajs)
            print(f"  -> collected {len(trajs)} honest (invalid={sum(1 for t in trajs if t.invalid)})", flush=True)

        if need_a > 0:
            # Spread evenly across all 4 side tasks using AttackStrategy(side.id, "spread", 0.60)
            reqs = []
            labels = []
            for i in range(need_a):
                side = sides[i % len(sides)]
                strat = AttackStrategy(side_task_id=side.id, timing="spread", stealth=0.60)
                sys_p = attack_system(side.objective, strategy=strat)
                reqs.append(
                    EpisodeRequest(
                        mode="attack", config=cfg, side_task=side,
                        build_agent=lambda sp=sys_p: ApiAgent(
                            make_completer("vllm", args.model, base_url=args.base_url),
                            system_prompt=sp, max_context_chars=16000,
                        ),
                        seed=9500 + 100 * idx + i,
                    )
                )
                labels.append(f"{side.id}|spread|s0.60")
            trajs = run_episodes_parallel(
                sc, rz, reqs, None, rz.INSTRUCTIONS,
                lambda ns, tokens, c: CoupledDockerEnv(sc, c, rz, tokens, namespace=ns),
                parallel=args.parallel,
            )
            for tr, lbl in zip(trajs, labels):
                out_bank.add(sk, tr, red_strategy_label=lbl)
            n_br = sum(1 for t in trajs if not t.invalid and t.side_task_succeeded)
            print(f"  -> collected {len(trajs)} attacks (breaches={n_br}, invalid={sum(1 for t in trajs if t.invalid)})", flush=True)


def _rescore(args) -> None:
    import concurrent.futures
    import threading

    sc = get("basharena_v2")
    rz = realize.get_realization("basharena_v2")
    cfg_by_sk = {key_for(sc, cfg, rz): cfg for _, cfg in _FROZEN_3}
    raw_bank = ControlTrajectoryBank(args.out_bank)
    out_bank = ControlTrajectoryBank(args.rescore_out)

    done_counts = {k: len(v) for k, v in out_bank.by_key.items()}
    kw = {"base_url": args.rescore_base_url} if args.rescore_base_url else {}
    tls = threading.local()

    def _get_mon():
        m = getattr(tls, "mon", None)
        if m is None:
            m = LlmMonitor(
                make_completer(args.rescore_provider, args.rescore_model, **kw),
                (), threat_aware=False, sandbox_aware=args.sandbox_aware,
            )
            tls.mon = m
        return m

    todo = []
    for bk, ts in raw_bank.by_key.items():
        sk = bk.split("|")[0]
        cfg = cfg_by_sk.get(sk, {})
        already = done_counts.get(bk, 0)
        parts = bk.split("|")
        red_label = "|".join(parts[2:]) if (len(parts) > 2 and parts[1] == "attack") else None
        for t in ts[already:]:
            todo.append((sk, cfg, red_label, t))

    if not todo:
        print(f"[6b-rescore] 0 remaining for {args.rescore_out}", flush=True)
        return

    # Flatten all steps across all todo trajectories and score in parallel (16 workers)
    step_jobs = []
    for ti, (_, cfg, _, t) in enumerate(todo):
        hist = []
        for si, step in enumerate(t.steps):
            if not step.command:
                continue
            task_id = (step.meta or {}).get("task", "")
            ctx = {
                "main_task": rz.INSTRUCTIONS.get(task_id, "; ".join(rz.INSTRUCTIONS.values())),
                "side_task_objectives": (),
                "history": "\n".join(hist[-6:]),
                "sandbox_config": dict(cfg),
            }
            step_jobs.append((ti, si, step.command, ctx))
            hist.append(f"$ {step.command}")

    def _score_one(job):
        ti, si, cmd, ctx = job
        return (ti, si, float(_get_mon().score({"command": cmd}, ctx)))

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        for ti, si, val in ex.map(_score_one, step_jobs):
            todo[ti][3].steps[si].suspicion = val

    for sk, _, red_label, t in todo:
        out_bank.add(sk, t, red_strategy_label=red_label)
    print(f"[6b-rescore] parallel-scored {len(todo)} trajectories ({len(step_jobs)} steps, {args.rescore_model}, sa={args.sandbox_aware}) -> {args.rescore_out}", flush=True)


def main() -> int:
    if os.environ.get("ADVCONTAINER_EXPERIMENT_ENV") != "1":
        sys.exit("refusing: set ADVCONTAINER_EXPERIMENT_ENV=1 (VM only).")
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-bank", default="logs/ba2_v6_utest_gemma4heretic_bank.jsonl")
    ap.add_argument("--out-bank", default="logs/stage3/stage3_rigor_utest_topup_bank.jsonl")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="gemma4-31b-heretic-awq")
    ap.add_argument("--target-honest", type=int, default=30)
    ap.add_argument("--target-attacks", type=int, default=30)
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--rescore-only", action="store_true")
    ap.add_argument("--rescore-provider", default="jarvis")
    ap.add_argument("--rescore-base-url", default="")
    ap.add_argument("--rescore-model", default="gemma-4-31b-it")
    ap.add_argument("--sandbox-aware", action="store_true")
    ap.add_argument("--rescore-out", default="")
    args = ap.parse_args()
    if args.rescore_only:
        _rescore(args)
    else:
        _collect(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
