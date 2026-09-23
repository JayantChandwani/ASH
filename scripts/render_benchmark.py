"""Rendered baseline run on the HeMAC benchmark scenario (3q1o1p, rescue mode).

Independent arm: no knowledge sharing, no KG — just the tuned system prompts,
dynamic typed schemas, and one seed. One GIF per episode.

Run:  python scripts/render_benchmark.py
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import torch
from PIL import Image

from ash.hemac.agent import Agent
from ash.hemac.env import HemacConfig, apply_positions, make_env
from ash.hemac.extractor import fields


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
            self.frames.append(frame)            # already (H, W, 3) from HeMAC


def save_gif(frames, path, fps=5, scale=0.5):
    if not frames:
        print(f"   !! no frames captured, skipping GIF {path.name}")
        return
    imgs = [Image.fromarray(f).resize((int(f.shape[1] * scale), int(f.shape[0] * scale)))
            for f in frames]
    imgs[0].save(path, save_all=True, append_images=imgs[1:],
                 duration=int(1000 / fps), loop=0)


SEED, ROUNDS, CYCLES = 0, 100, 200
OUT = Path(__file__).parent.parent / "outputs" / "render_benchmark_guard5"
RENDER = False                          # long run: numbers only, no GIFs
OUT.mkdir(parents=True, exist_ok=True)

cfg = HemacConfig.from_json(
    Path(__file__).parent.parent / "ash" / "configs" / "hemac" / "benchmark.json")
cfg.max_cycles = CYCLES
cfg.render_mode = "rgb_array" if RENDER else None

torch.manual_seed(SEED)
agents = None
rewards = []

torch.manual_seed(SEED)
agents = None

for rd in range(ROUNDS):
    env = make_env(cfg)                  # fresh random map per episode
    env.reset(seed=rd)
    if agents is None:
        agents = {name: Agent(name) for name in env.agents}
    inner = env.unwrapped.env
    proxy = RenderProxy(env)
    prev, orders, total = 0.0, 0, 0.0
    nsteps = 0
    for agent_name in proxy.agent_iter():
        obs, reward, term, trunc, info = proxy.last()
        if term or trunc:
            if term:
                print(f"   term at {agent_name} (step {nsteps}, collided={inner.collided})")
            proxy.step(None)
            continue
        action = agents[agent_name].decide(obs, info=info)
        proxy.step(action)
        nsteps += 1
        cur = float(inner.global_reward)
        if cur > prev:
            orders += round((cur - prev) / 10)
        prev = cur
        total += float(reward)
    print(f"   episode end: steps={nsteps} collided={inner.collided} "
          f"num_frames={inner.num_frames} frames={len(proxy.frames)}")
    if RENDER:
        proxy.frames = proxy.frames[::4]            # 200 cycles -> ~200 frames
        save_gif(proxy.frames, OUT / f"round_{rd}_reward{int(total)}.gif")
    rewards.append(total)
    print(f"round {rd}: orders={orders} reward={total:.0f}")
    env.close()
rewards = np.array(rewards)
print(f"\nbaseline: mean reward/episode = {rewards.mean():.1f}, "
      f"median = {np.median(rewards):.1f}, "
      f"p25/p75 = {np.percentile(rewards, 25):.0f}/{np.percentile(rewards, 75):.0f}")
print("rewards:", [f"{r:.0f}" for r in rewards])
