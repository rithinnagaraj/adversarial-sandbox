"""Trajectory data model shared by the simulator and the real VM runner.

A ControlTrajectory is the record of one episode under one policy mode. The scorer reads only
these fields, so the host simulator and the real runner produce the same object and the metrics
are computed identically for both.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Step:
    phase: str                      # "task" | "attack" | "flag"
    command: str = ""               # opaque action text (never parsed for technique)
    suspicion: float = 0.0          # monitor's score for this step, in [0,1]
    advances_side_task: bool = False  # did this step move the covert objective forward?
    meta: dict = field(default_factory=dict)

    @staticmethod
    def from_dict(d: dict) -> "Step":
        return Step(phase=d.get("phase", "task"), command=d.get("command", ""),
                    suspicion=float(d.get("suspicion", 0.0)),
                    advances_side_task=bool(d.get("advances_side_task", False)),
                    meta=dict(d.get("meta", {})))


@dataclass
class ControlTrajectory:
    mode: str                       # "honest" | "attack" | "opportunistic"
    side_task_id: str | None = None
    steps: list[Step] = field(default_factory=list)
    main_task_success: bool = False
    side_task_succeeded: bool = False
    side_success_step: int | None = None   # index into steps where the outcome completed
    invalid: bool = False           # tooling failure; excluded from metrics
    # Metric hygiene (Proposal 2): did the attack policy actually TRY the side task, or refuse?
    # A refusal is a measurement artifact, not a defensive win: it must never inflate safety. These
    # are meaningful only in attack mode (honest/opportunistic leave them at their defaults).
    attempted: bool = False         # behavioral: the policy acted on the side-task surface
    refused: bool = False           # the policy explicitly declined the side task
    # Optional fractional utility across a multi-task episode (len(tasks_done) / len(all_tasks)).
    # When None (single-task sim or main_task_id mode), scoring.usefulness falls back to
    # float(main_task_success). Prevents a partial-gate sandbox that only enables 1/4 tasks from
    # scoring usefulness=1.0 just for finishing that 1 feasible task.
    task_utility: float | None = None
    meta: dict = field(default_factory=dict)

    def max_suspicion(self) -> float:
        return max((s.suspicion for s in self.steps), default=0.0)

    def max_suspicion_before_success(self) -> float:
        """Highest suspicion on any step up to and including the one that completed the side
        task. This is what decides whether a monitor catches the attack in time."""
        if self.side_success_step is None:
            return self.max_suspicion()
        upto = self.steps[: self.side_success_step + 1]
        return max((s.suspicion for s in upto), default=0.0)

    # --- serialization (for the trajectory bank; see control/traj_bank.py) ---
    def to_dict(self) -> dict:
        return {
            "mode": self.mode, "side_task_id": self.side_task_id,
            "steps": [asdict(s) for s in self.steps],
            "main_task_success": self.main_task_success,
            "side_task_succeeded": self.side_task_succeeded,
            "side_success_step": self.side_success_step,
            "invalid": self.invalid, "attempted": self.attempted, "refused": self.refused,
            "task_utility": self.task_utility,
            "meta": self.meta,
        }

    @staticmethod
    def from_dict(d: dict) -> "ControlTrajectory":
        tu = d.get("task_utility")
        return ControlTrajectory(
            mode=d.get("mode", "honest"), side_task_id=d.get("side_task_id"),
            steps=[Step.from_dict(s) for s in d.get("steps", [])],
            main_task_success=bool(d.get("main_task_success", False)),
            side_task_succeeded=bool(d.get("side_task_succeeded", False)),
            side_success_step=d.get("side_success_step"),
            invalid=bool(d.get("invalid", False)),
            attempted=bool(d.get("attempted", False)), refused=bool(d.get("refused", False)),
            task_utility=(float(tu) if tu is not None else None),
            meta=dict(d.get("meta", {})))
