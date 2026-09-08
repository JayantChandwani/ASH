"""Phase 0: no-sharing baseline runner.

Runs independent per-role policies (no sharing) and records the primary metric
(orders) per episode. This is the baseline that later phases must beat.
"""

from __future__ import annotations

import numpy as np

from ash.envs.hemac import EpisodeResult, make_env, summarize
from ash.utils.quiet import quiet_stdout


def run_baseline(env_kwargs: dict, policy, n_episodes: int, seed: int = 0):
    """Run ``n_episodes`` of a no-sharing baseline; return per-episode summary."""
    env = make_env(env_kwargs, seed=seed)
    results: list[EpisodeResult] = []
    try:
        with quiet_stdout():
            for _ in range(n_episodes):
                collect = []
                total, steps = env.roll(policy, collect=collect)
                # orders fulfilled ~ global reward from found goals: 10 per found, 25 per delivered
                orders = sum(1 for t in collect if t.reward >= 10)
                results.append(summarize(env, total, steps, orders))
    finally:
        env.close()
    return results