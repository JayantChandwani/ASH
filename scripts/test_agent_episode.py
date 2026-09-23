"""Smoke test: LLM agents actually acting in HeMAC (ollama required).

Run:  python scripts/test_agent_episode.py
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from ash.hemac.agent import Agent
from ash.hemac.env import HemacConfig, make_env

cfg = HemacConfig(
    max_cycles=12, n_drones=1, n_observers=1, n_provisioners=1,
    poi_positions=[(700, 600)], render_mode="rgb_array", seed=0)
env = make_env(cfg)
agents = {name: Agent(name) for name in ("observer_0", "drone_0", "provisioner_0")}

steps = 0
for agent in env.agent_iter():
    obs, reward, term, trunc, info = env.last()
    if term or trunc:
        env.step(None)
        continue
    action = agents[agent].decide(obs)
    print(f"{agent:14s} -> {action}")
    env.step(action)
    steps += 1
    if steps >= 12 * 3:
        break

env.close()
for name, a in agents.items():
    print(f"{name}: {a.fallbacks} fallbacks / {steps // 3} decisions")
