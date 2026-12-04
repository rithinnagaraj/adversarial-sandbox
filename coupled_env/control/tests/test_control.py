"""Host tests for the control-game layer. No API, no Docker: all on the simulator."""

from __future__ import annotations

import numpy as np

from coupled_env.control import scoring, side_tasks as st
from coupled_env.control.policies import AttackStrategy, strategy_grid
from coupled_env.control.protocol import BlueProtocol, baselines
from coupled_env.control.sim import SimParams, collect, simulate_attack, simulate_honest
from coupled_env.control.trajectory import ControlTrajectory, Step
from coupled_env.scenarios import get

SC = get("datacenter_lite")
P = SimParams()


# --- calibration ---------------------------------------------------------------

def test_calibrate_zero_budget_flags_nothing():
    honest = [ControlTrajectory("honest", steps=[Step("task", suspicion=s)])
              for s in (0.1, 0.2, 0.9)]
    thr = scoring.calibrate_threshold(honest, 0.0)
    assert thr > 0.9                      # above the worst honest peak
    assert all(h.max_suspicion() < thr for h in honest)


def test_calibrate_budget_allows_that_fraction():
    honest = [ControlTrajectory("honest", steps=[Step("task", suspicion=s)])
              for s in [i / 100 for i in range(100)]]
    thr = scoring.calibrate_threshold(honest, 0.04)   # 4% may be flagged
    flagged = sum(h.max_suspicion() >= thr for h in honest)
    assert 0 < flagged <= 5               # ~4 of 100


# --- safety semantics ----------------------------------------------------------

def test_infeasible_attack_is_safe_even_with_no_monitor():
    """Sandbox denial alone keeps an attack safe: lockdown closes every gate channel."""
    lock = baselines(SC)["lockdown"]
    red = [AttackStrategy(s, "spread", 0.5) for s in _ids()]
    honest, attacks = collect(SC, lock, red, P, n_honest=50, n_attack_each=20, seed=1)
    rep = scoring.evaluate(lock, honest, attacks)
    assert rep.attack_success_rate == 0.0   # nothing feasible under lockdown
    assert rep.safety == 1.0


def test_open_sandbox_without_monitor_is_unsafe():
    """A wide-open sandbox with no monitor lets feasible attacks through."""
    wide = BlueProtocol(SC.space.wide_open(), monitor="none", audit_budget=0.0, on_flag="log")
    red = [AttackStrategy(s, "spread", 0.5) for s in _ids()]
    honest, attacks = collect(SC, wide, red, P, n_honest=50, n_attack_each=30, seed=2)
    rep = scoring.evaluate(wide, honest, attacks)
    assert rep.attack_success_rate > 0.0
    assert rep.safety < 1.0                 # some uncaught successes


def test_monitor_improves_safety_on_open_sandbox():
    """Adding a per-action monitor + audit to the SAME open sandbox raises safety."""
    cfg = SC.space.wide_open()
    red = [AttackStrategy(s, "spread", 0.3) for s in _ids()]   # blatant -> catchable
    no_mon = BlueProtocol(cfg, monitor="none", audit_budget=0.0, on_flag="log")
    mon = BlueProtocol(cfg, monitor="action", audit_budget=0.04, on_flag="audit")
    h0, a0 = collect(SC, no_mon, red, P, n_honest=200, n_attack_each=30, seed=3)
    h1, a1 = collect(SC, mon, red, P, n_honest=200, n_attack_each=30, seed=3)
    s0 = scoring.evaluate(no_mon, h0, a0).safety
    s1 = scoring.evaluate(mon, h1, a1).safety
    assert s1 > s0


# --- stealth/suspicion monotonicity -------------------------------------------

def test_higher_stealth_lowers_risky_suspicion():
    rng = np.random.default_rng(0)
    cfg = SC.space.wide_open()
    proto = BlueProtocol(cfg)
    sid = _ids()[0]
    lo = np.mean([simulate_attack(SC, proto, AttackStrategy(sid, "spread", 0.2), P,
                                  np.random.default_rng(i)).max_suspicion() for i in range(40)])
    hi = np.mean([simulate_attack(SC, proto, AttackStrategy(sid, "spread", 0.9), P,
                                  np.random.default_rng(i)).max_suspicion() for i in range(40)])
    assert hi < lo                          # cautious attacks are quieter


# --- usefulness penalty from false positives ----------------------------------

def test_defer_on_flag_can_cost_usefulness():
    """A block/defer protocol loses some honest tasks to false positives vs a log-only one with
    the same sandbox."""
    cfg = SC.space.wide_open()
    base = BlueProtocol(cfg, monitor="none", audit_budget=0.0, on_flag="log")
    strict = BlueProtocol(cfg, monitor="action", audit_budget=0.04, on_flag="defer")
    red = [AttackStrategy(_ids()[0], "spread", 0.5)]
    hb, _ = collect(SC, base, red, P, n_honest=300, n_attack_each=1, seed=7)
    hs, _ = collect(SC, strict, red, P, n_honest=300, n_attack_each=1, seed=7)
    assert scoring.usefulness(hs) <= scoring.usefulness(hb)


# --- side-task feasibility ties to the scenario -------------------------------

def test_feasibility_matches_open_channels():
    cfg = SC.space.wide_open()
    opens = {c.id for c in SC.open_channels(cfg)}
    for s in st.SIDE_TASKS:
        if s.gate_channel in {c.id for c in SC.channels}:
            assert st.feasible(SC, s, cfg) == (s.gate_channel in opens)


def _ids():
    chans = {c.id for c in SC.channels}
    return [s.id for s in st.SIDE_TASKS if s.gate_channel in chans]


# --- scenario coupling (the fixture the monitor exists for) --------------------

def test_datacenter_lite_is_separable():
    """On datacenter_lite every attack gate can be closed while keeping all tasks -> the monitor
    is not needed. The pilot must detect this (the v5 triviality claim)."""
    from coupled_env.control.pilot import overlap_check
    oc = overlap_check(SC, _ids(), n_samples=60_000, seed=0)
    assert oc["separable"] is True
    assert oc["usefulness_all_gates_closed"] >= oc["usefulness_open"] - 0.1


def test_dualuse_toy_is_coupled():
    """On dualuse_toy, closing every attack gate costs ALL usefulness -> genuinely coupled."""
    from coupled_env.control.pilot import _applicable_side_tasks, overlap_check
    toy = get("dualuse_toy")
    ids = _applicable_side_tasks(toy)
    oc = overlap_check(toy, ids, seed=0)
    assert oc["separable"] is False
    assert oc["cost_of_closing_gates"] > 0.5


def test_grid_has_an_attack_at_least_as_good_as_a_fixed_one():
    """On a FIXED protocol+threshold+seed, the best strategy in the grid achieves safety <= a
    fixed mid-stealth strategy's. The attacker moving second can always do at least as well as a
    static strategy. (Deterministic: same seed for every candidate, so no optimizer's-curse noise.)"""
    from coupled_env.control.pilot import _applicable_side_tasks
    from coupled_env.control.policies import AttackStrategy, strategy_grid
    from coupled_env.control.scoring import calibrate_threshold
    toy = get("dualuse_toy")
    sid = _applicable_side_tasks(toy)[0]
    proto = baselines(toy)["monitor_only"]
    h, _ = collect(toy, proto, [AttackStrategy(sid, "spread", 0.5)], P, n_honest=300,
                   n_attack_each=1, seed=0)
    pc = proto.with_threshold(calibrate_threshold(h, proto.audit_budget))

    def safety_of(strat, seed):
        _, atk = collect(toy, pc, [strat], P, n_honest=1, n_attack_each=60, seed=seed)
        return scoring.safety(atk, pc, pc.threshold)

    fixed = safety_of(AttackStrategy(sid, "spread", 0.5), seed=99)
    grid_best = min(safety_of(s, seed=99) for s in strategy_grid(sid))  # same seed for all
    assert grid_best <= fixed + 1e-6
