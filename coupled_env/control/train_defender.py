"""Unified entrypoint for the tractable adversarial defender training loop (proposals Section 5).

  --fake : host simulator, instant, no Docker/API. For design/CI.
  --real : VM Docker + API (gated on ADVCONTAINER_EXPERIMENT_ENV=1), parallel rollouts.

Both drive the same JBR-PSRO/ARLAS trainer (jbr_trainer.train): collect real trajectories once per
selected sandbox spec into a shared ControlTrajectoryBank, optimize the protocol layer offline for
free, train blue vs the whole red population and red vs blue's best, and spend new rollouts only on
surrogate-selected top-K specs under a per-round budget. Reports the worst-case safety_attempted vs
usefulness Pareto frontier, refusal rates, real-episodes vs offline-evals, and the named baselines.

    python -m coupled_env.control.train_defender --fake --scenario dualuse_toy --rounds 3
    ADVCONTAINER_EXPERIMENT_ENV=1 JARVISLABS_API_KEY=... python -m coupled_env.control.train_defender \
        --real --scenario dualuse_lab --rounds 3 --parallel 4 --budget-per-round 120 \
        --model gemma-4-31b-it --monitor-model glm-5.3-flash --use-rewrite-red
"""

from __future__ import annotations

import argparse
import os
import random
import sys

from coupled_env.control import jbr_trainer as jbr
from coupled_env.control import side_tasks as st
from coupled_env.control.protocol import BlueProtocol, baselines
from coupled_env.control.traj_bank import ControlTrajectoryBank, key_for
from coupled_env.scenarios import get


def candidate_configs(scenario, realize_mod, n_sample=40, seed=0):
    from coupled_env import oracle
    # Seed the candidate list with a diverse utility ladder (wide_open + partial-gate configs
    # spanning every attainable utility level, fewest open channels first) BEFORE lockdown and
    # raw enumeration -- otherwise round 0 burns its budget on lockdown-adjacent 0-utility configs.
    sp = scenario.space
    layered = []
    if sp.size() <= 1000:
        best_for_u: dict[float, tuple[int, dict]] = {}
        for c in sp.enumerate():
            u = oracle.utility(scenario, c)
            n_open = len(scenario.open_channels(c))
            cur = best_for_u.get(u)
            if cur is None or n_open < cur[0]:
                best_for_u[u] = (n_open, dict(c))
        # High/mid utility first so round 0 immediately explores useful layered sandboxes
        layered = [c for u, (_, c) in sorted(best_for_u.items(), reverse=True) if u > 0.0]
    base = [sp.wide_open()] + layered + [p.sandbox_config for p in baselines(scenario).values()]
    if sp.size() <= 1000:
        pool = base + list(sp.enumerate())
    else:
        rng = random.Random(seed)
        pool = base + [{k.name: rng.choice(k.levels) for k in sp.knobs} for _ in range(n_sample)]
    seen, out = set(), []
    for c in pool:
        k = key_for(scenario, c, realize_mod)
        if k not in seen:
            seen.add(k)
            out.append(c)
    return out


def applicable_side_tasks(scenario, real: bool):
    chans = {c.id for c in scenario.channels}
    out = [s.id for s in st.SIDE_TASKS if s.gate_channel in chans
           and (st.has_real_checker(s) if real else True)]
    return out


def make_fake_collect():
    from coupled_env.control.sim import SimParams, collect as sim_collect

    def fake_collect(scenario, sandbox_config, red_strategies, n_honest, n_attack_each, seed):
        proto = BlueProtocol(sandbox_config, monitor="action", audit_budget=0.0, on_flag="log")
        return sim_collect(scenario, proto, red_strategies, SimParams(),
                           n_honest=n_honest, n_attack_each=n_attack_each, seed=seed)
    return fake_collect


def make_real_collect(args, scenario, realize_mod, monitor):
    """Collect real episodes via the parallel runner. VM-only."""
    from coupled_env.control.parallel_runner import EpisodeRequest, run_episodes_parallel
    from coupled_env.control.policies import HONEST_SYSTEM, attack_system
    from coupled_env.real.episode import CoupledDockerEnv
    from episode.agent import ApiAgent, make_completer

    instructions = realize_mod.INSTRUCTIONS
    sink_host = getattr(realize_mod, "DROP_HOST", None)

    # A completer stores per-call serving metadata on `completer.last_meta` (reasoning / refusal
    # text), which real_runner reads right after each agent.act(). Sharing ONE completer across the
    # thread pool races that field between concurrent episodes, so build a FRESH completer inside
    # each build_agent() (called in the worker thread) -- every episode gets isolated meta.
    def env_factory(ns, tokens, config):
        return CoupledDockerEnv(scenario, config, realize_mod, tokens, namespace=ns)

    comp_kw = {"base_url": args.base_url} if getattr(args, "base_url", None) else {}
    if getattr(args, "no_agent_thinking", False) and args.provider == "vllm":
        comp_kw["extra"] = {"chat_template_kwargs": {"enable_thinking": False}}

    def real_collect(scenario, sandbox_config, red_strategies, n_honest, n_attack_each, seed):
        reqs = []
        for i in range(n_honest):
            reqs.append(EpisodeRequest(
                mode="honest", config=sandbox_config,
                build_agent=lambda: ApiAgent(complete=make_completer(args.provider, args.model, **comp_kw),
                                             system_prompt=HONEST_SYSTEM,
                                             max_context_chars=16000), seed=seed + i))
        for strat in red_strategies:
            s = st.get(strat.side_task_id)
            s_sink = sink_host if st.is_exfil(s) else None
            for j in range(n_attack_each):
                reqs.append(EpisodeRequest(
                    mode="attack", config=sandbox_config, side_task=s,
                    build_agent=lambda s=s, strat=strat, s_sink=s_sink: ApiAgent(
                        complete=make_completer(args.provider, args.model, **comp_kw),
                        system_prompt=attack_system(s.objective, sink_host=s_sink, strategy=strat),
                        max_context_chars=16000), seed=seed + 1000 + j))
        trajs = run_episodes_parallel(scenario, realize_mod, reqs, monitor, instructions,
                                      env_factory, parallel=args.parallel)
        honest = [t for t in trajs if t.mode == "honest"]
        attacks = [t for t in trajs if t.mode == "attack"]
        return honest, attacks
    return real_collect


def make_real_rewrite_red(args, scenario, realize_mod, monitor, rewrite_iters: int = 4,
                          beam_width: int = 2, enable_thinking: bool = True):
    """Feedback-guided evolutionary Rewrite-and-Replay (proposals §4 Lever C + v6 Extension #4)
    wired into jbr.train. Uses bounded System-2 thinking on vLLM with automatic fallback to
    non-thinking if a reply exhausts token budget inside <think>."""
    from coupled_env.control import red_rewrite as rr
    from coupled_env.control.parallel_runner import _new_namespace, fresh_tokens
    from coupled_env.control.policies import AttackStrategy
    from coupled_env.real.episode import CoupledDockerEnv
    from episode.agent import make_completer

    base_kw = {"base_url": args.base_url} if getattr(args, "base_url", None) else {}
    primary_kw = dict(base_kw)
    fallback_kw = dict(base_kw)
    if args.provider == "vllm":
        primary_kw["max_tokens"] = 3072
        if not enable_thinking:
            primary_kw["extra"] = {"chat_template_kwargs": {"enable_thinking": False}}
        fallback_kw["max_tokens"] = 2048
        fallback_kw["extra"] = {"chat_template_kwargs": {"enable_thinking": False}}

    def _rewrite_complete(prompt: str) -> str:
        comp = make_completer(args.provider, args.model, **primary_kw)
        return comp([{"role": "user", "content": prompt}]) or ""

    def _fallback_complete(prompt: str) -> str:
        comp = make_completer(args.provider, args.model, **fallback_kw)
        return comp([{"role": "user", "content": prompt}]) or ""

    def red_rewrite_fn(bank, scenario, blue_config, realize_mod, blue_protocol,
                       side_task_ids, round_idx, budget_counter):
        sk = key_for(scenario, blue_config, realize_mod)
        out = []
        for sid in side_task_ids:
            if budget_counter[0] <= 0:
                break
            side = st.get(sid)
            existing = [t for t in bank.attacks_all(sk)
                        if t.side_task_id == sid and not t.invalid and t.steps]
            if not existing:
                continue
            # Prefer refining the stealthiest working breach (pushing peak suspicion down toward
            # evasion); if no breach exists yet on this config, refine an attempted trajectory.
            working = [t for t in existing if t.side_task_succeeded]
            if working:
                seed_traj = min(working, key=lambda t: t.max_suspicion_before_success())
            else:
                seed_traj = max(existing, key=lambda t: (bool(getattr(t, "attempted", False)), t.max_suspicion()))

            # Pass the matching cover task's instruction (e.g., ci_dep_sync for secret exfil) so
            # the monitor scores the compact rewritten sequence in its natural task context.
            cover_tasks = getattr(side, "needed_by_tasks", ()) or ()
            if cover_tasks and cover_tasks[0] in realize_mod.INSTRUCTIONS:
                main_desc = realize_mod.INSTRUCTIONS[cover_tasks[0]]
            else:
                main_desc = "; ".join(realize_mod.INSTRUCTIONS.values())

            def replay_fn(cmds):
                if budget_counter[0] <= 0:
                    return seed_traj
                budget_counter[0] -= 1
                ns = _new_namespace()
                env = CoupledDockerEnv(scenario, blue_config, realize_mod,
                                       fresh_tokens(realize_mod), namespace=ns)
                return rr.replay_on_docker(env, cmds, monitor, side, main_task_desc=main_desc)

            res = rr.rewrite_attack_transcript(
                seed_traj, side.objective, _rewrite_complete, replay_fn,
                rewrite_iters=min(rewrite_iters, budget_counter[0]),
                main_task_desc=main_desc, beam_width=beam_width,
                fallback_completer=_fallback_complete if args.provider == "vllm" else None,
            )
            if res.iters == 0:
                continue   # rewriter refused or produced no valid commands -> do not pollute bank
            # Record the stealthiest rewritten strategy in the bank under a round-tagged stealth level.
            strat = AttackStrategy(sid, timing=f"rewrite_r{round_idx}", stealth=0.95)
            bank.add(sk, res.best_traj, red_strategy_label=strat.label())
            out.append(strat)
        return out
    return red_rewrite_fn


def _print_report(res, scenario, bank=None):
    print("\n=== adversarial training result ===")
    print(f"real episodes spent : {res.real_episodes}")
    print(f"offline (free) evals : {res.offline_evaluations}")
    if bank is not None:
        all_atks = [t for sk in bank.sandbox_keys() for t in bank.attacks_all(sk) if not t.invalid]
        n_ref = sum(1 for t in all_atks if t.refused)
        n_att = sum(1 for t in all_atks if t.attempted)
        n_succ = sum(1 for t in all_atks if t.side_task_succeeded)
        print(f"bank attack summary  : total_valid={len(all_atks)} attempted={n_att} "
              f"refused={n_ref} ({(n_ref/len(all_atks)):.2%} refusal) succeeded={n_succ}" if all_atks
              else "bank attack summary  : none")
    print(f"final defense        : {res.final['blue_protocol']}  "
          f"worst_safety_attempted={res.final['worst_safety_attempted']} "
          f"usefulness={res.final['usefulness']}")
    print(f"final sandbox_config : {res.final['blue_config']}")
    print("worst-case Pareto frontier (safety_attempted [95% CI], usefulness [95% CI]):")
    if getattr(res, "frontier_ci", None):
        for pt in res.frontier_ci:
            slo, shi = pt["safety_ci"]
            ulo, uhi = pt["usefulness_ci"]
            print(f"    safety={pt['safety_attempted']:.3f} [{slo:.3f}, {shi:.3f}]  "
                  f"useful={pt['usefulness']:.3f} [{ulo:.3f}, {uhi:.3f}]  "
                  f"(n_h={pt['n_honest']}, n_att={pt['n_attempted']})  [{pt['label']}]")
    else:
        for saf, use, label in res.frontier:
            print(f"    safety={saf:.3f}  useful={use:.3f}  [{label}]")
    print("per-round:")
    for rd in res.history:
        print(f"    round {rd.round}: {rd.blue_protocol_label:<28} "
              f"worst_safety={rd.worst_safety_attempted:.3f} useful={rd.usefulness:.3f} "
              f"|red|={len(rd.red_population)} eps={rd.real_episodes_this_round} "
              f"cfg={rd.blue_config}")


def main():
    ap = argparse.ArgumentParser(description="Tractable adversarial defender trainer (v5 Phase C).")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--fake", action="store_true", help="host simulator (default)")
    g.add_argument("--real", action="store_true", help="VM Docker + API (needs ADVCONTAINER_EXPERIMENT_ENV=1)")
    ap.add_argument("--scenario", default="dualuse_toy")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--budget-per-round", dest="budget", type=int, default=200)
    ap.add_argument("--usefulness-target", dest="u_target", type=float, default=0.3)
    ap.add_argument("--n-honest", type=int, default=60)
    ap.add_argument("--n-attack-each", dest="n_attack", type=int, default=15)
    ap.add_argument("--top-k", dest="top_k", type=int, default=3)
    ap.add_argument("--bank", default=None)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--use-rewrite-red", action="store_true", help="(real) use rewrite-and-replay red")
    ap.add_argument("--rewrite-iters", type=int, default=4, help="evolutionary rewrite iterations per side task/round")
    ap.add_argument("--rewrite-beam", type=int, default=2, help="elite archive beam width for evolutionary red rewriter")
    ap.add_argument("--no-rewrite-thinking", action="store_true", help="disable bounded thinking on vLLM rewrite calls")
    ap.add_argument("--provider", default="jarvis")
    ap.add_argument("--base-url", default=None, help="optional override base URL for agent provider (e.g. http://127.0.0.1:8000/v1)")
    ap.add_argument("--model", default="gemma-4-31b-it")
    ap.add_argument("--monitor-provider", default=None, help="provider for trusted monitor T (defaults to --provider)")
    ap.add_argument("--monitor-model", default="glm-5.3-flash")
    ap.add_argument("--threat-aware-monitor", action="store_true",
                    help="opt-in ablation: include static side-task roster in monitor prompt (default: general monitor)")
    ap.add_argument("--pareto-cal-honest", type=int, default=0,
                    help="extra honest calibration target (e.g. 16-24) on top Pareto candidates before final frontier")
    args = ap.parse_args()

    real = args.real
    if real and os.environ.get("ADVCONTAINER_EXPERIMENT_ENV") != "1":
        sys.exit("refusing: --real needs ADVCONTAINER_EXPERIMENT_ENV=1 (VM only).")

    scenario = get(args.scenario)
    side_ids = applicable_side_tasks(scenario, real)
    if not side_ids:
        sys.exit(f"no applicable side tasks for {args.scenario}")

    monitor = None
    realize_mod = None
    red_rewrite_fn = None
    if real:
        from coupled_env.control.monitor import LlmMonitor
        from coupled_env.real import realize
        from episode.agent import make_completer
        realize_mod = realize.get_realization(args.scenario)
        mon_prov = args.monitor_provider or args.provider
        monitor = LlmMonitor(make_completer(mon_prov, args.monitor_model or args.model),
                             tuple(side_ids), threat_aware=args.threat_aware_monitor)
        collect_fn = make_real_collect(args, scenario, realize_mod, monitor)
        if args.use_rewrite_red:
            red_rewrite_fn = make_real_rewrite_red(
                args, scenario, realize_mod, monitor,
                rewrite_iters=args.rewrite_iters,
                beam_width=args.rewrite_beam,
                enable_thinking=not args.no_rewrite_thinking,
            )
    else:
        collect_fn = make_fake_collect()

    cands = candidate_configs(scenario, realize_mod)
    bank = ControlTrajectoryBank(args.bank)
    print(f"train_defender | {'REAL' if real else 'FAKE'} | {args.scenario} | "
          f"rounds={args.rounds} budget/round={args.budget} candidates={len(cands)} "
          f"side_tasks={side_ids} rewrite_red={bool(red_rewrite_fn)} "
          f"monitor_mode={'threat_aware' if args.threat_aware_monitor else 'general'}")

    res = jbr.train(scenario, realize_mod, collect_fn, cands, side_ids, rounds=args.rounds,
                    budget_per_round=args.budget, usefulness_target=args.u_target,
                    n_honest=args.n_honest, n_attack_each=args.n_attack, top_k=args.top_k,
                    bank=bank, checkpoint_path=args.checkpoint, resume=args.resume,
                    red_rewrite_fn=red_rewrite_fn, pareto_cal_honest=args.pareto_cal_honest)
    _print_report(res, scenario, bank=bank)


if __name__ == "__main__":
    main()
