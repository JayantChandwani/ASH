"""Rendered live run: FedE + strategy + lexicon, typed outputs, GPU ollama.

One seed (0), one episode per round; every episode is captured frame-by-frame
and saved as an animated GIF so the run can be watched after the fact.

Run:  python scripts/render_fede_lexicon.py
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import torch
from PIL import Image

from ash.hemac.env import HemacConfig, apply_positions, make_env
from ash.hemac.extractor import RuleExtractor
from ash.fede.client import FedClient
from ash.fede.server import FedServer
from ash.fede.simulation import run_round
from ash.knowledge import KnowledgeGraph, _nomic
from ash.hemac.runner import ROLES, _pois, run_episode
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
        frame = self._env.render()               # (W, H, 3) from surfarray
        if frame is not None:
            self.frames.append(np.transpose(frame, (1, 0, 2)))  # -> (H, W, 3)


def save_gif(frames, path, fps=5, scale=0.5):
    imgs = [Image.fromarray(f).resize((int(f.shape[1] * scale), int(f.shape[0] * scale)))
            for f in frames]
    imgs[0].save(path, save_all=True, append_images=imgs[1:],
                 duration=int(1000 / fps), loop=0)


SEED, ROUNDS, CYCLES = 0, 5, 30
OUT = Path(__file__).parent.parent / "outputs" / "render_fede_lexicon"
OUT.mkdir(parents=True, exist_ok=True)

cfg = HemacConfig.from_json(
    Path(__file__).parent.parent / "ash" / "configs" / "hemac" / "default.json")
cfg.max_cycles = CYCLES
cfg.render_mode = "rgb_array"

torch.manual_seed(SEED)

kgs = {r: KnowledgeGraph(embed_fn=_nomic) for r in ROLES}
clients = [FedClient(r, kg) for r, kg in kgs.items()]
server = FedServer()
extractor = RuleExtractor(pois=_pois(cfg))
strategy = StrategyExtractor()
env = make_env(cfg)

from ash.hemac.agent import Agent
agents = {name: Agent(name) for name in env.agents}

for rd in range(ROUNDS):
    env.reset(seed=SEED * 1000 + rd)
    apply_positions(env, cfg)
    proxy = RenderProxy(env)
    ep = run_episode(proxy, agents, extractor, kgs, strategy)
    proxy.frames = proxy.frames[::2]              # halve frames: 60-frame GIFs
    gif = OUT / f"round_{rd}_orders{ep['orders']}.gif"
    save_gif(proxy.frames, gif)
    print(f"round {rd}: orders={ep['orders']} reward={ep['reward']} "
          f"-> {gif.name} ({len(proxy.frames)} frames)")
    run_round(server, clients, local_epochs=5, share_lexicon=True)

env.close()
print("done; GIFs in", OUT)
