# v5 Phase C (tractable adversarial trainer) — progress / resume notes

Spec: proposals §4 & §5 — make the red-vs-blue defender loop tractable on one VM (~200–400 real
episodes) via (1) trajectory bank + free offline protocol optimization, (2) JBR-PSRO/ARLAS
population training + empirical surrogate, (3) rewrite-and-replay cheap red best-response,
(4) validated parallel Docker execution, (5) a unified `train_defender` CLI.

All host-first, `--fake` fully unit-tested; real paths gated on `ADVCONTAINER_EXPERIMENT_ENV=1`.

## Component checklist
- [x] `trajectory.py`: `Step.from_dict`, `ControlTrajectory.to_dict/from_dict` — DONE
- [x] `coupled_env/control/traj_bank.py`: `ControlTrajectoryBank` — DONE (tested)
- [x] `coupled_env/control/offline_opt.py`: `optimize_protocol_offline(...)` — DONE (tested; exact
      reproduction of scoring.evaluate verified; schedule variant present)
- [x] `coupled_env/control/red_rewrite.py`: replay_commands + rewrite_attack_transcript + fake
      substrate + mock completer — DONE (test_red_rewrite.py, 5 pass)
- [x] `coupled_env/control/jbr_trainer.py`: Surrogate + asymmetric population train() + budget +
      checkpoint/resume — DONE (test_jbr.py, 4 pass). NOTE: `train()` returns TrainResult(history,
      frontier, real_episodes, offline_evaluations, final). `collect_fn` signature:
      `(scenario, sandbox_config, red_strategies, n_honest, n_attack_each, seed) -> (honest,attacks)`;
      the fake adapter is in test_jbr.py `fake_collect` (monitoring OFF so honest is RAW). The
      single `final` pick maximizes worst-case safety (can be the lockdown corner); layered options
      live on `frontier`.
- [x] `coupled_env/control/parallel_runner.py`: DONE (test_parallel.py, 5 pass) — `run_parallel`
      (order + per-item exception isolation), `run_episodes_parallel` (unique ns/tokens, best-effort
      namespaced-volume cleanup incl. advc-dul-etc-<ns>), `replay_prefix`. `validate_parallel.py`
      written (VM smoke, scripted no-LLM agent, checks no bleed + no leaked containers/volumes).
- [x] `coupled_env/control/train_defender.py`: DONE. Unified CLI --fake/--real with all required
      flags; prints Pareto (safety_attempted vs usefulness), real-episodes-vs-offline-evals, final
      defense, per-round. --fake smoke verified on dualuse_toy (3 rounds) AND dualuse_lab (2 rounds).
- [x] tests: test_offline.py (6), test_red_rewrite.py (5), test_jbr.py (4), test_parallel.py (5) —
      20 Phase C tests. Full suite **97 pass, 0 regressions**.
- [x] `train_defender --fake --scenario dualuse_toy --rounds 3` smoke test — PASSES.

## STATUS: PHASE C COMPLETE (2026-11-28). All host-testable; real paths gated + written but not yet
run on the VM. VM commands to run next:
  # parallel isolation smoke (no paid LLM):
  ADVCONTAINER_EXPERIMENT_ENV=1 python -m coupled_env.control.validate_parallel
  # real adversarial training (paid LLM, gemma attacker + glm monitor), parallel 4:
  ADVCONTAINER_EXPERIMENT_ENV=1 JARVISLABS_API_KEY=... python -m coupled_env.control.train_defender \
      --real --scenario dualuse_lab --rounds 3 --parallel 4 --budget-per-round 120 \
      --model gemma-4-31b-it --monitor-model glm-5.3-flash --bank logs/dul_bank.jsonl \
      --checkpoint logs/dul_ck.json
KNOWN CAVEATS for the real run: (1) ship the Phase C files + re-run vm/setup.sh is NOT needed (no
infra change); just ship coupled_env/control/*. (2) dualuse_lab parallel auto-creates
advc-dul-etc-<ns> per episode (docker volume auto-create on mount) and parallel_runner cleans it up;
the advc-dul-worker proc holder is ns-scoped via proc_holder_name(ns). (3) --use-rewrite-red flag is
parsed but the rewrite red move is not yet wired into jbr_trainer's red step (red currently uses the
strategy grid) — that wiring is the one remaining nice-to-have.

## Review fixes (2026-11-28) — agent code review of Phase C

A reviewer agent found real bugs that would waste or distort a real VM run. Fixed before any paid
run:

CRITICAL (fixed + regression-tested):
1. **Red strategy variety on `--real`.** `make_real_collect` built the IDENTICAL `attack_system`
   prompt for every strategy in a side task's grid, so `_red_best_response` burned real episodes on
   12 duplicate labels and blue faced no adaptive adversary. FIX: `policies.attack_system(...,
   strategy=)` now renders `(timing, stealth)` into a distinct per-run playbook; `make_real_collect`
   passes the strategy through. (`--use-rewrite-red` is still a no-op — now the ONLY remaining
   nice-to-have; the prompt-variant fix already makes the grid search meaningful.)
2. **Un-sampled/lockdown configs scored safety=1.0 and won.** `_worst_safety_over_pop` defaulted an
   un-sampled strategy's safety to 1.0 and, when `best` was None, accepted the sandbox-only point
   regardless of the usefulness target — so a config that got 0 episodes scored (1.0, 0.0) and beat
   a tested, useful one. FIX: the helper now requires honest AND attempted-attack coverage, takes
   the worst only over strategies actually sampled, and returns **None** (unevaluable) when there is
   no coverage or no protocol meets the target; all callers skip None. Blue move is two-pass (prefer
   target-meeting; fall back to best-covered) with a no-coverage guard.
3. **Surrogate ignored usefulness_target when choosing specs to sample.** Ranking used only
   `pred_safety_optimistic` + uncertainty, so lockdown specs (safety 1.0) always ranked first. FIX:
   rank by `(meets_target, pred_safety_optimistic, uncertainty)`.
4. **Shared completer race under `--parallel`.** One `completer` was shared across the thread pool;
   `completer.last_meta` (reasoning/refusal text, read by real_runner) races between concurrent
   episodes. FIX: a fresh `make_completer(...)` is built inside each `build_agent()` (per episode).
   The shared LlmMonitor is safe — it reads only the return value, never `last_meta`, and the
   completer is stateless at the transport layer (fresh urllib request per call).
5. **Non-exfil side tasks mis-marked refused when blocked.** `attempted` keyed only on drop-sink
   contact, which config_backdoor/plant_implant never make, so a BLOCKED attack became
   refused=True and its defensive win was thrown out of safety_attempted. FIX: real_runner
   dispatches attempt detection by kind — exfil keeps the sink-contact signal; non-exfil counts as
   attempted when the policy did work and did not explicitly decline.

MODERATE (fixed):
- **Wrong per-round episode count.** `real_episodes_this_round` dropped the red-move spend; now
  `budget_per_round - bc[0]` (blue + red).
- **`--resume` at completion lost final/history.** Resuming at `start_round == rounds` ran no loop
  and returned all-None final. Now `blue_best` is recomputed offline from the persisted bank.
- **Broken Control-Tax schedule.** `_front_loaded_caught` RAISED the per-step threshold with step
  index, so `decay>0` audited strictly LESS and could never help. Replaced with a budget-preserving
  front-loader (`calibrate_schedule_base`): audit harder early, re-calibrated so the honest FP
  budget is held; `decay=0` reproduces the flat threshold to the digit.

DEFERRED (methodology call for Rithin — NOT a bug fix):
- **Same-set threshold calibration.** offline_opt / jbr calibrate the threshold and compute
  usefulness on the SAME honest list (scoring.evaluate does too, by contract — a test asserts exact
  reproduction). A held-out calibration split would be more rigorous but (a) changes headline
  numbers' meaning, (b) halves calibration data on ~40–60 honest runs (more variance), and (c)
  breaks the report_for==evaluate exact-reproduction contract. The bias is consistent across
  candidates, so it barely moves rankings. Left as-is pending your decision on whether to adopt a
  held-out split across the whole scoring stack.

Regression tests added: `test_real_runner_hygiene.py` (2, fake env/agent — attempt/refusal
dispatch), `test_offline.py` (+2 — schedule decay=0 == flat, schedule preserves honest budget),
`test_jbr.py` (+4 — unevaluable config returns None, refused-only is unevaluable, surrogate
meets_target, resume-at-completion recomputes final).

## Key facts / decisions
- `cache.realized_key(scenario, config, realize_mod)` is the non-circular sandbox key (reuse it).
- Offline opt is free because per-step `suspicion` is fixed at collection; only threshold/audit/
  on_flag post-processing varies. Calibrate on held-out honest split, score on attacks.
- `scoring.evaluate(protocol, honest, attacks)` already gives safety / safety_attempted / refusal.
- Host sim: `coupled_env/control/sim.py::collect(scenario, protocol, strategies, params, n_honest,
  n_attack_each, seed)` returns (honest, attacks) ControlTrajectory lists; sim attacks set
  `attempted=True`.
- `game.py::play/red_best_response/blue_best_response` is the existing (non-cached) loop to beat.

## Status: IN PROGRESS — see checkboxes. Full suite was 77 passing before Phase C started.
