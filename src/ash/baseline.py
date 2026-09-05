"""Phase 0: no-sharing baseline runner.

Runs independent per-role policies (no sharing) and records the primary metric
(orders/hour) per episode. This is the baseline that later phases must beat.
"""

from __future__ import annotations

import builtins
import contextlib

import numpy as np

from ash.envs.hemac import EpisodeResult, make_env, summarize
@contextlib.contextmanager
def _quiet_hemac():
    """Suppress HeMAC's per-step 'no obstacles! infinite comm range' print while running."""
    real_print = builtins.print
    noisy = "no obstacles! infinite comm range"

    def filtered(*args, **kwargs):
        if any(isinstance(a, str) and a == noisy for a in args):
            return
        real_print(*args, **kwargs)

    builtins.print = filtered
    try:
        yield
    finally:
        builtins.print = real_print


def run_episode(env, policy, max_steps=2000):
    """Run one episode, collecting transitions. Returns (total_reward, steps, orders)."""
    collect = []
    total, steps = env.roll(policy, max_steps=max_steps, collect=collect)
    # orders fulfilled ~ global reward from found goals: 10 per found, 25 per delivered
    rewards = [t.reward for t in collect]
    orders = sum(1 for r in rewards if r >= 10)
    return total, steps, orders


def run_baseline(env_kwargs: dict, policy, n_episodes: int, seed: int = 0, episode_seconds: float = 300.0):
    """Run ``n_episodes`` of a no-sharing baseline; return per-episode summary."""
    env = make_env(env_kwargs, seed=seed)
    results: list[EpisodeResult] = []
    try:
        with _quiet_hemac():
            for _ in range(n_episodes):
                total, steps, orders = run_episode(env, policy)
                results.append(
                    summarize(env, total, steps, orders, episode_seconds)
                )
    finally:
        env.close()
    return results


def _avg(results, key):
    return np.mean([getattr(r, key) for r in results])

