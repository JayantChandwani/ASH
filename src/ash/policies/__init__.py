"""No-sharing baseline policies.

Phase 0 delivers a *no-sharing baseline*: per-role policies that never consult
any shared knowledge. Two light options:

- ``random_policy``: uniform sampling from each agent's action space.
- ``scripted_policy``: a simple deterministic per-role heuristic (drone chases
  the communicated goal; observer patrols; provisioner samples).

The primary metric (orders/hour) is measured in :mod:`ash.baseline`.
"""

from __future__ import annotations

import numpy as np

ZERO = np.zeros(3, np.float32)


def random_policy(action_space, obs, agent):
    """Uniform random action for any agent; works with Box/Discrete spaces."""
    return action_space.sample()


def scripted_policy(action_space, obs, agent):
    """Tiny per-role heuristics; no cross-agent / shared knowledge used."""
    if agent.startswith("drone"):
        # obs: [to_goal_x, to_goal_y, charge, to_base_x, to_base_y, d1..d4, ...]
        # continuous Box(3,): [vx, vy, recharge]
        v = np.clip([obs[0], obs[1], 0.0], action_space.low, action_space.high)
        return v.astype(np.float32)  # chase commun. goal
    # observer & provisioner use Discrete(n) spaces in this config -> pick a valid idx
    return 0
