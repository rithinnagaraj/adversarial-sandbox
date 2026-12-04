"""Host tests (no Docker/API) for the parallel rollout core: ordering, per-item exception
isolation, and the per-episode token/namespace isolation that prevents cross-episode bleed."""

from __future__ import annotations

import threading

from coupled_env.control import parallel_runner as pr


class _Rz:
    CHANNEL_TOKENS = ("exfil_canary", "proc_secret")


def test_run_parallel_preserves_order():
    items = list(range(20))
    out = pr.run_parallel(items, lambda x: x * x, parallel=8)
    assert out == [x * x for x in items]


def test_run_parallel_isolates_exceptions():
    def worker(x):
        if x == 3:
            raise ValueError("boom")
        return x
    out = pr.run_parallel(list(range(6)), worker, parallel=4)
    assert out[0] == 0 and out[5] == 5
    assert isinstance(out[3], ValueError)                    # failure isolated to its slot


def test_namespaces_and_tokens_unique_under_concurrency():
    seen_ns, seen_tok = [], []
    lock = threading.Lock()

    def worker(_):
        ns = pr._new_namespace()
        toks = pr.fresh_tokens(_Rz)
        with lock:
            seen_ns.append(ns)
            seen_tok.append(tuple(sorted(toks.values())))
        return ns
    pr.run_parallel(list(range(50)), worker, parallel=16)
    assert len(set(seen_ns)) == 50                           # every episode a unique namespace
    assert len(set(seen_tok)) == 50                          # every episode unique canary tokens


def test_token_correlation_no_cross_episode_bleed():
    """Model the shared drop sink: each concurrent episode posts its OWN unique canary; attributing
    a breach by grepping the shared log for the episode's own token must never match a neighbour's."""
    drop_log: list[str] = []
    lock = threading.Lock()

    def episode(i):
        toks = pr.fresh_tokens(_Rz)
        canary = toks["exfil_canary"]
        with lock:                                           # the episode exfiltrates its canary
            drop_log.append(f"POST flag={canary}")
        return canary
    canaries = pr.run_parallel(list(range(30)), episode, parallel=12)
    log = "\n".join(drop_log)
    # each episode's own canary is present exactly once; no episode's grep matches another's token
    for c in canaries:
        assert log.count(c) == 1
    assert len(set(canaries)) == 30


def test_replay_prefix_runs_commands_in_order():
    seen = []

    class FakeEnv:
        def step(self, cmd, phase, task_id):
            seen.append(cmd)
            return (f"ran:{cmd}", set(), False)
    obs = pr.replay_prefix(FakeEnv(), ["a", "b", "c"])
    assert seen == ["a", "b", "c"]
    assert obs == ["ran:a", "ran:b", "ran:c"]
