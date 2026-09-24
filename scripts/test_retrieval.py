"""Live smoke: extraction + knowledge recall + LLM decisions + one FedE round.

Run:  python scripts/test_retrieval.py   (ollama required)
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from ash.hemac.agent import Agent
from ash.hemac.env import HemacConfig, make_env
from ash.hemac.extractor import RuleExtractor
from ash.fede.server import FedServer
from ash.fede.simulation import run_round
from ash.fede.client import FedClient
from ash.knowledge import KnowledgeGraph, _nomic

cfg = HemacConfig(
    max_cycles=6, n_drones=1, n_observers=1, n_provisioners=1,
    poi_positions=[(700, 600)], render_mode="rgb_array", seed=0)
env = make_env(cfg)

kg_by_role = {r: KnowledgeGraph(embed_fn=_nomic) for r in ("observer", "drone", "provisioner")}
clients = [FedClient(r, kg) for r, kg in kg_by_role.items()]
server = FedServer()
agents = {name: Agent(name) for name in ("observer_0", "drone_0", "provisioner_0")}

def episode(tag: str):
    """One LLM episode; returns nothing, prints drone recall samples."""
    steps = 0
    for agent_name in env.agent_iter():
        obs, reward, term, trunc, _ = env.last()
        if term or trunc:
            env.step(None)
            continue
        role = agent_name.split("_")[0]
        triples = ex.extract(role, agent_name, obs)
        kg_by_role[role].add(triples)
        recall = kg_by_role[role].recall(triples)
        if role == "drone" and steps < 3:
            print(f"[{tag}] {agent_name} knowledge:\n{recall or '  (none yet)'}\n")
        env.step(agents[agent_name].decide(obs, recall))
        steps += 1
        if steps >= 6 * 3:
            break

ex = RuleExtractor(pois=[("target_1", 700.0, 600.0)])
episode("round-0")
losses = run_round(server, clients)
episode("round-1")
losses = run_round(server, clients)

print("registry:", server.registry)
for c in clients:
    print(f"{c.name}: {len(c.kg.triples)} triples, last losses "
          f"{[f'{x:.2f}' for x in losses.get(c.name, [])] if losses else ''}")
env.close()
