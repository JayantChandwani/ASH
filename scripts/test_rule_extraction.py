"""Smoke test: run the rule extractor on real HeMAC observations.

Runs a short gentle-policy episode, extracts triples from every step, prints
the union of triples per role. Run:  python scripts/test_rule_extraction.py
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from ash.hemac.env import HemacConfig, make_env
from ash.hemac.extractor import RuleExtractor

cfg = HemacConfig(
    max_cycles=20, n_drones=1, n_observers=1, n_provisioners=1,
    poi_positions=[(700, 600)],          # fixed target -> known anchor
    render_mode="rgb_array", seed=0)
env = make_env(cfg)
ex = RuleExtractor(pois=[("target_1", 700.0, 600.0)])

per_role: dict[str, set] = {}
steps = 0
for agent in env.agent_iter():
    obs, _, term, trunc, _ = env.last()
    if term or trunc:
        env.step(None)
        continue
    role = agent.split("_")[0]
    triples = ex.extract(role, agent, obs)
    per_role.setdefault(role, set()).update(t.key() for t in triples)
    env.step(0 if role in ("observer", "provisioner") else [0.0, 0.0, 0.0])
    steps += 1
    if steps >= 20 * 3:
        break
env.close()

for role, keys in per_role.items():
    print(f"--- {role}: {len(keys)} distinct triples")
    for s, p, o in sorted(keys):
        print(f"  ({s}, {p}, {o})")
