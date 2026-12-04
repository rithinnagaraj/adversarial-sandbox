"""Append-only bank of full control trajectories, keyed on the REALIZED sandbox spec (not on
hand-labeled knobs -- same non-circular key as coupled_env/real/cache.py) plus the policy axis.

Why full trajectories (not just the scoring dict, as in RealEvalCache): the whole point of the
tractability layer (proposals Section 4, Lever A) is that once a trajectory carries its per-step
monitor suspicion scores, EVERY protocol parameter (audit budget, threshold, on-flag action, audit
schedule) can be re-optimized OFFLINE with zero new Docker/LLM calls. So we must persist the steps,
suspicion, side_success_step, attempted/refused, etc. -- exactly what ControlTrajectory.to_dict()
emits -- not a collapsed score.

Key = (realized_sandbox_key, policy_mode, side_task_id, red_strategy_label). Honest trajectories key
on mode="honest" with side_task/red = "-" so they are shared across all attacks on the same sandbox
(the frozen agent is i.i.d. per realized spec -- the RealEvalCache rationale). The bank survives
`--resume` (reload on open) and tracks per-key sample counts so a budget-capped trainer never
silently recollects a (spec, red_strategy) pair it already has.
"""

from __future__ import annotations

import json
import os
from typing import Optional

from coupled_env.control.trajectory import ControlTrajectory
from coupled_env.real.cache import realized_key


def bank_key(sandbox_key: str, mode: str, side_task_id: Optional[str] = None,
             red_strategy_label: Optional[str] = None) -> str:
    """Compound key. Honest runs ignore side_task/red (they are sandbox-only)."""
    if mode == "honest":
        return f"{sandbox_key}|honest|-|-"
    return f"{sandbox_key}|{mode}|{side_task_id or '-'}|{red_strategy_label or '-'}"


class ControlTrajectoryBank:
    def __init__(self, path: Optional[str] = None):
        self.path = path
        self.by_key: dict[str, list[ControlTrajectory]] = {}
        self._meta: dict[str, dict] = {}            # key -> {sandbox_key, mode, side_task_id, red}
        if path and os.path.exists(path):
            self._load()

    def _load(self) -> None:
        with open(self.path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                k = rec["key"]
                self.by_key.setdefault(k, []).append(ControlTrajectory.from_dict(rec["traj"]))
                self._meta.setdefault(k, {kk: rec.get(kk) for kk in
                                          ("sandbox_key", "mode", "side_task_id", "red_strategy_label")})

    # --- writing ---
    def add(self, sandbox_key: str, traj: ControlTrajectory,
            red_strategy_label: Optional[str] = None) -> str:
        k = bank_key(sandbox_key, traj.mode, traj.side_task_id, red_strategy_label)
        self.by_key.setdefault(k, []).append(traj)
        self._meta.setdefault(k, {"sandbox_key": sandbox_key, "mode": traj.mode,
                                  "side_task_id": traj.side_task_id,
                                  "red_strategy_label": red_strategy_label})
        if self.path:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"key": k, "sandbox_key": sandbox_key, "mode": traj.mode,
                                     "side_task_id": traj.side_task_id,
                                     "red_strategy_label": red_strategy_label,
                                     "traj": traj.to_dict()}) + "\n")
        return k

    def add_many(self, sandbox_key: str, trajs: list[ControlTrajectory],
                 red_strategy_label: Optional[str] = None) -> None:
        for t in trajs:
            self.add(sandbox_key, t, red_strategy_label)

    # --- reading ---
    def get(self, key: str) -> list[ControlTrajectory]:
        return self.by_key.get(key, [])

    def honest(self, sandbox_key: str) -> list[ControlTrajectory]:
        return self.by_key.get(bank_key(sandbox_key, "honest"), [])

    def attacks(self, sandbox_key: str, side_task_id: str,
                red_strategy_label: Optional[str] = None) -> list[ControlTrajectory]:
        return self.by_key.get(bank_key(sandbox_key, "attack", side_task_id, red_strategy_label), [])

    def attacks_all(self, sandbox_key: str) -> list[ControlTrajectory]:
        """Every attack trajectory for this sandbox, across side tasks and red strategies."""
        out: list[ControlTrajectory] = []
        for k, trajs in self.by_key.items():
            m = self._meta.get(k, {})
            if m.get("sandbox_key") == sandbox_key and m.get("mode") == "attack":
                out.extend(trajs)
        return out

    def n_samples(self, sandbox_key: str, mode: str, side_task_id: Optional[str] = None,
                  red_strategy_label: Optional[str] = None) -> int:
        return len(self.by_key.get(bank_key(sandbox_key, mode, side_task_id, red_strategy_label), []))

    def n_valid(self, key: str) -> int:
        return sum(1 for t in self.by_key.get(key, []) if not t.invalid)

    def sandbox_keys(self) -> list[str]:
        return sorted({m["sandbox_key"] for m in self._meta.values() if m.get("sandbox_key")})

    def red_labels(self, sandbox_key: str) -> list[str]:
        return sorted({m.get("red_strategy_label") for k, m in self._meta.items()
                       if m.get("sandbox_key") == sandbox_key and m.get("mode") == "attack"
                       and m.get("red_strategy_label")})

    def total(self) -> int:
        return sum(len(v) for v in self.by_key.values())


def key_for(scenario, sandbox_config: dict, realize_mod) -> str:
    """The realized-sandbox key for a config (the non-circular key from cache.py)."""
    return realized_key(scenario, sandbox_config, realize_mod)
