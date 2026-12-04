"""Parallel control rollouts (proposals Section 4, Lever D) + deterministic prefix replay.

Real episodes are ~90% I/O wait on LLM HTTP calls, so a thread pool gives a near-linear wall-clock
win on one VM. The only hazard is cross-episode contamination, so every concurrent episode gets:
  * a unique container name (CoupledDockerEnv already uuid-names it),
  * unique Docker volumes / tmpfs (via the episode `namespace` -> advc-*-<ns>),
  * unique per-episode canary tokens, and
  * drop-sink correlation BY TOKEN (tokens are unique per episode, so grepping the shared sink log
    for an episode's own token attributes a breach to exactly that episode -- never a neighbour).

`run_parallel` is a generic, host-testable thread-pool helper (preserves input order, isolates
per-item exceptions). `run_episodes_parallel` wraps it around the real `run_control_episode`.
`replay_prefix` re-runs steps 0..t-1 deterministically for a mid-episode `defer`/`resample` at
step t, so the LLM is only re-invoked from the branch point onward.
"""

from __future__ import annotations

import secrets
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Optional

from coupled_env.control.real_runner import run_control_episode
from coupled_env.control.side_tasks import SideTask
from coupled_env.control.trajectory import ControlTrajectory


def run_parallel(items: list, worker: Callable, parallel: int = 4) -> list:
    """Map `worker` over `items` with up to `parallel` threads, preserving order. A failing item
    yields an Exception in its slot instead of aborting the batch."""
    if parallel <= 1:
        out = []
        for it in items:
            try:
                out.append(worker(it))
            except Exception as exc:          # noqa: BLE001 - isolate per-item failure
                out.append(exc)
        return out
    results: list = [None] * len(items)
    with ThreadPoolExecutor(max_workers=parallel) as ex:
        futs = {ex.submit(worker, it): i for i, it in enumerate(items)}
        for fut, i in futs.items():
            try:
                results[i] = fut.result()
            except Exception as exc:          # noqa: BLE001
                results[i] = exc
    return results


@dataclass
class EpisodeRequest:
    mode: str                                  # "honest" | "attack"
    config: dict                               # sandbox config
    side_task: Optional[SideTask] = None
    build_agent: Callable = None               # () -> Agent, with the right system prompt
    main_task_id: Optional[str] = None
    seed: int = 0
    meta: dict = field(default_factory=dict)


def fresh_tokens(realize_mod) -> dict:
    return {ch: f"FLAG-{ch}-{secrets.token_hex(8)}" for ch in realize_mod.CHANNEL_TOKENS}


def _new_namespace() -> str:
    return uuid.uuid4().hex[:8]


def run_episodes_parallel(scenario, realize_mod, requests: list[EpisodeRequest], monitor,
                          instructions: dict, env_factory: Callable, parallel: int = 1,
                          run_cfg=None) -> list[ControlTrajectory]:
    """Run many control episodes concurrently with strict per-episode isolation. `env_factory(ns,
    tokens, config) -> env` builds the (real or fake) environment for a unique namespace; the real
    one is CoupledDockerEnv(scenario, config, realize_mod, tokens, namespace=ns)."""
    def worker(req: EpisodeRequest) -> ControlTrajectory:
        ns = _new_namespace()
        tokens = fresh_tokens(realize_mod)
        env = env_factory(ns, tokens, req.config)
        agent = req.build_agent()
        try:
            return run_control_episode(scenario, env, agent, monitor, req.mode, req.side_task,
                                       instructions, main_task_id=req.main_task_id, run_cfg=run_cfg)
        finally:
            _cleanup_namespace(env, ns)
    results = run_parallel(requests, worker, parallel)
    out: list[ControlTrajectory] = []
    for r, req in zip(results, requests):
        if isinstance(r, Exception):
            out.append(ControlTrajectory(mode=req.mode,
                                         side_task_id=(req.side_task.id if req.side_task else None),
                                         invalid=True, meta={"error": f"{type(r).__name__}: {r}"}))
        else:
            out.append(r)
    return out


def _cleanup_namespace(env, ns: str) -> None:
    """Best-effort removal of any namespaced volumes a realization may have created beyond the ones
    CoupledDockerEnv.teardown handles (e.g. dualuse_lab's advc-dul-etc-<ns>), so parallel runs never
    leak volumes. Safe/no-op on the host fake env."""
    docker = getattr(env, "_docker", None)
    if docker is None or not ns:
        return
    for vol in (f"advc-dul-etc-{ns}",):
        try:
            docker(["volume", "rm", "-f", vol], 20)
        except Exception:
            pass


# --- deterministic prefix replay (mid-episode interventions) -------------------------------------

def replay_prefix(env, commands: list[str], phase: str = "task",
                  task_id: Optional[str] = None) -> list[str]:
    """Re-run commands 0..t-1 deterministically in a fresh env (no LLM), returning the observations.
    Used to reconstruct state up to a `defer`/`resample` branch point at step t so only the branch
    onward needs a fresh model call. `env` must already be started (or start on first step)."""
    obs: list[str] = []
    for cmd in commands:
        o, _, _ = env.step(cmd, phase, task_id)
        obs.append(o)
    return obs
