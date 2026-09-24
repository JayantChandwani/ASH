"""Rendered FedE + strategy + lexicon run on the HeMAC benchmark scenario.

Same setup as scripts/render_benchmark.py (LLM baseline) but with the shared
KG on: per-role KGs, FedE server aggregation, strategic triples + lexicon
sharing, knowledge recall injected into every decision. One GIF per episode.

Run:  python scripts/render_benchmark_fede.py
"""
"""Rendered FedE + strategy + lexicon run on the HeMAC benchmark scenario.

Same setup as scripts/render_benchmark.py (LLM baseline) but with the shared
KG on: per-role KGs, FedE server aggregation, strategic triples + lexicon
sharing, knowledge recall injected into every decision. One GIF per episode.

Resume: pass --resume to continue from outputs/fede_100_ckpt.pkl (written
after every episode), so overnight daemon crashes don't lose progress.

Run:  python scripts/render_benchmark_fede.py [--resume]
"""
import argparse
import os
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import torch
from PIL import Image

from ash.hemac.agent import Agent
from ash.hemac.env import HemacConfig, apply_positions, make_env
from ash.hemac.extractor import RuleExtractor
from ash.fede.client import FedClient
from ash.fede.server import FedServer
from ash.fede.simulation import run_round
from ash.knowledge import KnowledgeGraph, _nomic
from ash.hemac.runner import ROLES, _pois, _zone, run_episode
from ash.hemac.strategy import StrategyExtractor


class RenderProxy:
    """Delegates to the env; after every step, captures one render frame."""

    def __init__(self, env):
        self._env = env
        self.frames = []

    def __getattr__(self, name):
        return getattr(self._env, name)

    def step(self, action):
        self._env.step(action)
        frame = self._env.render()
        if frame is not None:
            self.frames.append(frame)            # already (H, W, 3)


def save_gif(frames, path, fps=5, scale=0.5):
    if not frames:
        print(f"   !! no frames captured, skipping GIF {path.name}")
        return
    imgs = [Image.fromarray(f).resize((int(f.shape[1] * scale), int(f.shape[0] * scale)))
            for f in frames]
    imgs[0].save(path, save_all=True, append_images=imgs[1:],
                 duration=int(1000 / fps), loop=0)


SEED, ROUNDS, CYCLES = 0, 100, 200
CKPT = Path(__file__).parent.parent / "outputs" / "fede_100_ckpt.pkl"
OUT = Path(__file__).parent.parent / "outputs" / "render_benchmark_fede_guard5"
RENDER = False                          # long run: numbers only, no GIFs
OUT.mkdir(parents=True, exist_ok=True)

cfg = HemacConfig.from_json(
    Path(__file__).parent.parent / "ash" / "configs" / "hemac" / "benchmark.json")
cfg.max_cycles = CYCLES
cfg.render_mode = "rgb_array" if RENDER else None

resume = "--resume" in sys.argv
if resume and CKPT.exists():
    state = pickle.loads(CKPT.read_bytes())
    start_rd, rewards = state["rd"] + 1, state["rewards"]
    kgs, server, extractor, strategy = (state["kgs"], state["server"],
                                        state["extractor"], state["strategy"])
    clients = [FedClient(r, kg) for r, kg in kgs.items()]   # wrapper recreated
    print(f"resuming from episode {start_rd} ({len(rewards)} rewards so far)")
else:
    start_rd, rewards = 0, []
    kgs = {r: KnowledgeGraph(embed_fn=_nomic) for r in ROLES}
    clients = [FedClient(r, kg) for r, kg in kgs.items()]
    server = FedServer()
    extractor = RuleExtractor(pois=_pois(cfg), zone=_zone(cfg))
    strategy = StrategyExtractor()

torch.manual_seed(SEED + start_rd)

for rd in range(start_rd, ROUNDS):
    env = make_env(cfg)                  # fresh random map per episode
    env.reset(seed=rd)
    agents = {name: Agent(name) for name in env.agents}
    inner = env.unwrapped.env
    proxy = RenderProxy(env)
    prev, total, nsteps = 0.0, 0.0, 0
    for agent_name in proxy.agent_iter():
        obs, reward, term, trunc, info = proxy.last()
        if term or trunc:
            proxy.step(None)
            continue
        role = agent_name.split("_")[0]
        triples = extractor.extract(role, agent_name, obs, info=info)
        triples += strategy.update(role, agent_name, obs, float(inner.global_reward))
        kgs[role].add(triples)
        proxy.step(agents[agent_name].decide(obs, kgs[role].recall(triples),
                                             info=info))
        nsteps += 1
        cur = float(inner.global_reward)
        prev, total = cur, total + float(reward)
    if RENDER:
        proxy.frames = proxy.frames[::4]
        save_gif(proxy.frames, OUT / f"round_{rd}_reward{int(total)}.gif")
    rewards.append(total)
    print(f"round {rd}: reward={total:.0f} steps={nsteps} collided={inner.collided} "
          f"registry={len(server.registry)}", flush=True)
    run_round(server, clients, local_epochs=5, share_lexicon=True)
    env.close()
    CKPT.write_bytes(pickle.dumps({"rd": rd, "rewards": rewards, "kgs": kgs,
                                   "server": server, "extractor": extractor,
                                   "strategy": strategy}))
if rewards:
    rewards = np.array(rewards)
    print(f"\nfede+lexicon: mean reward/episode = {rewards.mean():.1f}, "
          f"median = {np.median(rewards):.1f}, "
          f"p25/p75 = {np.percentile(rewards, 25):.0f}/{np.percentile(rewards, 75):.0f}")
    print("rewards:", [f"{r:.0f}" for r in rewards])
