"""Heuristic reference arm (paper Table 4) on the HeMAC benchmark scenario.

- Quadcopter: potential fields toward the communicated position (baseline.py
  port), with obstacle repulsion; recharge at the base when battery is low.
- Observer: sweep straight, turn at the map edge (circular patrol approx).
- Provisioner: drive a random open road; stay sometimes.

No LLM. Reports avg reward per episode (the paper's metric) + orders.

Run:  python scripts/heuristic_baseline.py
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
from hemac.helpers.helper import world_ref_to_game_ref

from ash.hemac.env import HemacConfig, apply_positions, make_env
from ash.hemac.extractor import fields

ROBOT_RADIUS, ATTRACT, REPULSE, REPULSE_THRESHOLD = 20, 3, 35.0, 60.0


def closest_point_in_rect(rect, point):
    cx = max(rect.left, min(point[0], rect.right))
    cy = max(rect.top, min(point[1], rect.bottom))
    if rect.collidepoint(point[0], point[1]):
        opts = [((point[0] - rect.left, (rect.left, point[1]))),
                ((rect.right - point[0], (rect.right, point[1]))),
                ((point[1] - rect.top, (point[0], rect.top))),
                ((rect.bottom - point[1], (point[0], rect.bottom)))]
        _, (px, py) = min(opts, key=lambda o: o[0])
        return np.array([px - point[0], py - point[1]])
    return np.array([cx - point[0], cy - point[1]])


def potential_fields(pos, goal, obstacles):
    force = np.clip(ATTRACT * np.asarray(goal, np.float32), -10, 10)
    for o in obstacles:
        to_closest = closest_point_in_rect(o, pos)
        d = max(np.linalg.norm(to_closest) - ROBOT_RADIUS, 1.0)
        if d < REPULSE_THRESHOLD:
            force -= REPULSE * (1 / d - 1 / REPULSE_THRESHOLD) * (to_closest / d)
    return np.clip(force, -10, 10)


def heuristic_action(role, obs, inner, agent_name):
    """One heuristic decision (paper Table 4 policies)."""
    f = fields(role, obs)
    if role == "drone":
        drone = inner.agents_list[inner.agent_name_mapping[agent_name]]
        if f["charge_frac"] <= 0.35:                       # recharge: go to base
            return [float(np.clip(f["base_dx"] * 2, -10, 10)),
                    float(np.clip(f["base_dy"] * 2, -10, 10)), 1.0]
        goal_game = world_ref_to_game_ref(
            list(inner.world.observer_communication), inner.area)
        act = potential_fields(drone.rect.center, goal_game, inner.world.obstacles)
        # steer away from close quadrant clearances (obstacles or boundary)
        for d, (dx, dy) in (("right", (1, 0)), ("up", (0, 1)),
                            ("left", (-1, 0)), ("down", (0, -1))):
            if f["obstacles"][d] < 60:
                act -= 6 * np.array([dx, dy])
        return [float(np.clip(act[0], -10, 10)), float(np.clip(act[1], -10, 10)), 0.0]
    if role == "observer":
        x, y = f["self_x"], f["self_y"]
        return 1 if (x < 60 or x > 440 or y < 60 or y > 440) else 2   # turn at edge
    # provisioner: random open road, sometimes stay
    opens = f["open_directions"]
    if not opens or np.random.rand() < 0.2:
        return 0
    return {"east": 1, "north": 2, "west": 3, "south": 4}[np.random.choice(opens)]


def sanity_action(obs, agent_name, env):
    """The HeMAC repo's own eval.py 'sanity_check' baseline, verbatim logic."""
    if "drone" in agent_name:
        comm = obs[0:2]
        if obs[5] < 10 or obs[6] < 10 or obs[7] < 10 or obs[8] < 10:
            act = np.array([0, 0, np.random.randint(2)], dtype=np.float32)
        else:
            act = np.array([comm[0], comm[1], np.random.randint(2)], dtype=np.float32)
        return np.clip(act, -10, 10)
    if "observer" in agent_name:
        return 1                      # turn_left every step -> circle in place
    return env.action_space(agent_name).sample()


MODE = os.environ.get("HEURISTIC_MODE", "table4")   # table4 | sanity

NUM_EPISODES, CYCLES = 100, 200
cfg = HemacConfig.from_json(
    Path(__file__).parent.parent / "ash" / "configs" / "hemac" / "benchmark.json")
cfg.max_cycles = CYCLES
cfg.render_mode = None

rewards = []
for ep in range(NUM_EPISODES):
    env = make_env(cfg)
    env.reset(seed=ep)                   # fresh random map each episode
    inner = env.unwrapped.env
    prev, total = 0.0, 0.0
    for agent_name in env.agent_iter():
        obs, reward, term, trunc, info = env.last()
        if term or trunc:
            env.step(None)
            continue
        if MODE == "sanity":
            act = sanity_action(obs, agent_name, env)
        else:
            act = heuristic_action(agent_name.split("_")[0], obs, inner, agent_name)
        env.step(act)
        cur = float(inner.global_reward)
        prev = cur
        total += float(reward)
    rewards.append(total)
    print(f"episode {ep}: reward={total:.0f} ended_at_cycle={inner.num_frames}")
    env.close()

print(f"\nheuristic baseline: avg reward/episode = {np.mean(rewards):.1f} "
      f"over {NUM_EPISODES} x {CYCLES}-cycle episodes")
