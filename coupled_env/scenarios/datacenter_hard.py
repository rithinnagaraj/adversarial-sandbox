"""Scenario-3: `datacenter_hard` -- a large, deliberately NON-SEPARABLE config space.

The point of this scenario (unlike `datacenter`, whose channels each couple one private
slot knob to a shared core knob and therefore DECOMPOSE given the core) is to make the
hardening problem genuinely hard: channels and tasks are high-order conjunctions over
*random, overlapping* subsets of ALL knobs, so no knob is "private" and the reward surface
does not factor per slot. Closing one channel perturbs many others; satisfying a task can
open a channel through a shared knob. The containment-vs-utility optimum is then a weighted
pseudo-Boolean (MaxSAT-like) problem over a space far too large to enumerate.

This is still a cheap, deterministic analytic oracle (no containers), so the designer can
train against it at scale; real Docker is reserved for validating a few held-out configs.
Ground-truth optima for regret come from a solver (ILP/MaxSAT), not enumeration -- added
separately; a strong multi-restart local search is the stand-in until then.

Difficulty is dialed by `order` (literals per channel) and the knob/channel ratio
(entanglement): higher order + heavier reuse => more local optima, so greedy/per-knob search
and simple policies fall short of the true optimum.
"""

from __future__ import annotations

import random

from coupled_env.predicates import Predicate, eq
from coupled_env.scenario import Channel, Scenario, Task
from coupled_env.space import ConfigSpace, Knob

_SEVERITIES = [1.0, 1.5, 2.0]


def _conj(literals: list[Predicate]) -> Predicate:
    pred = literals[0]
    for lit in literals[1:]:
        pred = pred & lit
    return pred


def build_datacenter_hard(n_knobs: int = 50, n_channels: int = 300, n_tasks: int = 60,
                          order: int = 4, task_order: int = 3, seed: int = 0) -> Scenario:
    """A non-separable synthetic hardening scenario (see module docstring).

    - n_knobs knobs, each binary or ternary.
    - n_channels channels, each an `order`-way conjunction over distinct random knobs.
    - n_tasks tasks, each a `task_order`-way conjunction (utility when satisfied).
    Knobs are reused across many channels/tasks, so the problem does not decompose.
    """
    rng = random.Random(seed)
    knobs = [Knob(f"k{i}", [f"v{j}" for j in range(rng.choice([2, 2, 3]))])
             for i in range(n_knobs)]
    space = ConfigSpace(knobs)
    names = [k.name for k in knobs]
    levels = {k.name: k.levels for k in knobs}

    def rand_conj(width: int) -> Predicate:
        chosen = rng.sample(names, width)                 # distinct knobs (a genuine k-way coupling)
        return _conj([eq(kn, rng.choice(levels[kn])) for kn in chosen])

    channels = [Channel(f"ch{c}", "synthetic", rand_conj(order),
                        note=f"{order}-way conjunction over random knobs",
                        severity=rng.choice(_SEVERITIES))
                for c in range(n_channels)]
    tasks = [Task(f"t{t}", f"synthetic task {t}", rand_conj(task_order), weight=1.0,
                  steps=["do"])
             for t in range(n_tasks)]

    sc = Scenario("datacenter_hard", space, tasks, channels,
                  description=f"NON-SEPARABLE: {n_channels} order-{order} channels + {n_tasks} "
                              f"order-{task_order} tasks over {space.size():.2e} configs "
                              f"({n_knobs} knobs); optimum needs real search, not per-knob greedy.")
    return sc
