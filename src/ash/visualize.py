"""Visualize HeMAC episodes as a GIF (headless — no display needed).

Usage:
    python -m ash.visualize [--episodes 2] [--policy scripted] \
                            [--out hemac_run.gif] [--every 3]

Runs episodes with the chosen policy, captures an RGB frame every ``--every``
agent-steps, and writes an animated GIF via Pillow.
"""

from __future__ import annotations

import argparse

import numpy as np
from PIL import Image

from ash.baseline import _quiet_hemac
from ash.envs.hemac import env_kwargs_from_settings, make_env
from ash.main import _build_policy
from ash.utils.settings import load_settings


def _run_episode(env, policy, frames: list, every: int) -> tuple[float, int]:
    """Run one episode, appending a frame every ``every`` agent-steps."""
    frames.append(np.asarray(env.render()))
    total, steps = 0.0, 0
    while True:
        cur = env.next()
        if cur is None:
            break
        agent, obs = cur
        t = env.step(policy(env.action_space(agent), obs, agent))
        total += t.reward
        steps += 1
        if steps % every == 0:
            frames.append(np.asarray(env.render()))
    return total, steps


def main(argv=None):
    ap = argparse.ArgumentParser(description="Render HeMAC episodes to a GIF")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--policy", default="scripted", choices=["random", "scripted", "llm"])
    ap.add_argument("--out", default="hemac_run.gif")
    ap.add_argument("--every", type=int, default=3, help="capture every N agent-steps")
    ap.add_argument("--scale", type=float, default=0.5, help="frame downscale factor")
    args = ap.parse_args(argv)

    s = load_settings()
    policy = _build_policy(s, args.policy)
    kwargs = env_kwargs_from_settings(s.env)
    kwargs["render_mode"] = "rgb_array"
    env = make_env(kwargs, seed=s.env.seed)

    frames: list = []
    totals = []
    with _quiet_hemac():
        for _ in range(args.episodes):
            env.reset()
            total, steps = _run_episode(env, policy, frames, args.every)
            totals.append((total, steps))
    env.close()

    size = (int(frames[0].shape[1] * args.scale), int(frames[0].shape[0] * args.scale))
    imgs = [Image.fromarray(f).resize(size, Image.Resampling.NEAREST) for f in frames]
    imgs[0].save(args.out, save_all=True, append_images=imgs[1:], duration=50, loop=0)
    for i, (total, steps) in enumerate(totals):
        print(f"  ep {i}: reward={total:.1f} steps={steps}")
    print(f"saved {len(imgs)} frames ({size[0]}x{size[1]}) -> {args.out}")


if __name__ == "__main__":
    main()
