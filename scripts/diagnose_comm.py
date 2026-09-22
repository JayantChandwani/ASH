"""Pinpoint #2: scripted observer (no LLM); log comm mechanics on detection.

Run:  python scripts/diagnose_comm.py
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np

from ash.env_hemac import HemacConfig, apply_positions, make_env

cfg = HemacConfig.from_json(
    Path(__file__).parent.parent / "ash" / "configs" / "hemac" / "default.json")
cfg.max_cycles = 100
cfg.render_mode = None

env = make_env(cfg)
inner = env.unwrapped.env
env.reset(seed=0)
apply_positions(env, cfg)

DRONE = [0.0, 0.0, 0.0]
provisioner = 0
script = {0: 2, 1: 1, 2: 2, 3: 0}          # observer: straight/right mix

steps = 0
for agent_name in env.agent_iter():
    obs, reward, term, trunc, info = env.last()
    if term or trunc:
        env.step(None)
        continue
    if "drone" in agent_name:
        action = [0.0, 0.0, 0.0]
    elif "observer" in agent_name:
        ob = inner.agents_list[inner.agent_name_mapping[agent_name]]
        action = script[steps % 4]
        before = (ob.goal_estimation, tuple(np.round(inner.world.observer_communication, 1)))
    else:
        action = 0
    env.step(action)
    if "observer" in agent_name:
        if ob.goal_in_view or ob.goal_estimation is not None:
            goals = [(round(g.x, 1), round(g.y, 1)) for g in inner.goals]
            print(f"step {steps:3d} pos=({ob.x:.0f},{ob.y:.0f}) DETECTED est={ob.goal_estimation} "
                  f"comm={np.round(inner.world.observer_communication, 1).tolist()} goals={goals}")
    steps += 1
    if steps >= 400:
        break
env.close()
