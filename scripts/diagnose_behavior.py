"""Diagnostic: one episode, per-step log of provisioner bounds + drone goals.

Run:  python scripts/diagnose_behavior.py
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from ash.hemac.agent import Agent
from ash.hemac.env import HemacConfig, apply_positions, make_env
from ash.hemac.extractor import fields

CYCLES = 30
cfg = HemacConfig.from_json(
    Path(__file__).parent.parent / "ash" / "configs" / "hemac" / "default.json")
cfg.max_cycles = CYCLES
cfg.render_mode = None

env = make_env(cfg)
inner = env.unwrapped.env
agents = {name: Agent(name) for name in env.agents}
env.reset(seed=0)
apply_positions(env, cfg)

prov_name = next(n for n in inner.agents if "provisioner" in n)
prov = inner.agents_list[inner.agent_name_mapping[prov_name]]

steps = 0
for agent_name in env.agent_iter():
    obs, reward, term, trunc, info = env.last()
    if term or trunc:
        print(f"!! episode ends at {agent_name} (term={term}, trunc={trunc}, "
              f"collided={inner.collided}, prov out_of_bound={prov.out_of_bound}, "
              f"prov pos=({prov.x:.0f},{prov.y:.0f}))")
        env.step(None)
        continue
    action = agents[agent_name].decide(obs)
    env.step(action)
    f = fields(agent_name.split("_")[0], obs)
    if "drone" in agent_name:
        print(f"{agent_name:14s} act={str(action):22s} goal=({f['goal_dx']:+.0f},{f['goal_dy']:+.0f}) "
              f"base=({f['base_dx']:+.0f},{f['base_dy']:+.0f}) bat={f['charge_frac']:.0%}")
    elif "observer" in agent_name:
        print(f"{agent_name:14s} act={action!s:22s} detected={f['target_detected']}")
    else:
        print(f"{agent_name:14s} act={action!s:22s} open={f['open_directions']} "
              f"pos=({prov.x:.0f},{prov.y:.0f}) oob={prov.out_of_bound}")
    steps += 1
    if steps >= CYCLES * 4:
        break
env.close()
