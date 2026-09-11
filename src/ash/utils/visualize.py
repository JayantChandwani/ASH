"""Visualize HeMAC episodes as a GIF (headless — no display needed).

Usage:
    python -m ash.utils.visualize [--episodes 1] [--policy oracle] \
                            [--out hemac_run.gif] [--every 3]

Runs episodes with the chosen policy, captures an RGB frame every ``--every``
agent-steps, and writes an animated GIF via Pillow.
"""

from __future__ import annotations

import argparse

import numpy as np
from PIL import Image

from ash.core.agent import LLMAgent
from ash.envs import lazy_load
from ash.utils.quiet import quiet_stdout
from ash.utils.settings import load_settings


def oracle_policy(area_size: tuple[int, int]):
    """Near-perfect hand-written policies — a *reference demo* of the scaled
    task running as intended: the observer sweeps without penalties, the drone
    chases and holds the communicated goal, the provisioner shadows the drone
    (so charging works when batteries are finite). Not a research policy;
    exists only for visualization."""
    import numpy as np

    w, h = area_size
    look = 50.0  # boundary lookahead (world units) for the observer sweep

    def policy(action_space, obs, agent):
        role = agent.split("_")[0]
        if role == "observer":
            heading, x, y = obs[3], obs[4], obs[5]
            px, py = x + look * np.cos(heading), y + look * np.sin(heading)
            if not (10.0 < px < w - 10.0 and 10.0 < py < h - 10.0):
                return 0  # turn right until heading points back inward
            return 2
        if role == "drone":
            tx, ty, battery = float(obs[0]), float(obs[1]), float(obs[2])
            if battery < 0.3:
                v = [0.0, 0.0, 1.0]  # dock at base to recharge
            elif tx * tx + ty * ty < 64.0:
                v = [0.0, 0.0, 0.0]  # hover: goal reached (waiting for pickup/drop)
            else:
                v = [tx, ty, 0.0]  # chase the communicated goal
                # creep near obstacles/boundary — a full-speed overshoot here
                # ends the episode (HeMAC terminates on any drone collision)
                if min(float(obs[5]), float(obs[6]), float(obs[7]), float(obs[8])) < 20.0:
                    v = [0.3 * c for c in v]
            return np.clip(np.array(v, np.float32), action_space.low, action_space.high)
        # provisioner: shadow the closest drone along the road grid, honouring
        # which directions are currently drivable (obs[4..7] <-> actions 1..4)
        dx, dy = float(obs[2]), float(obs[3])
        first = (1 if dx > 0 else 3, abs(dx)) if abs(dx) > abs(dy) else (2 if dy > 0 else 4, abs(dy))
        second = (2 if dy > 0 else 4, abs(dy)) if first[0] in (1, 3) else (1 if dx > 0 else 3, abs(dx))
        for act, need in (first, second):
            if need > 25.0 and obs[3 + act] == 1:
                return act
        return 0

    return policy


def main(argv=None):
    ap = argparse.ArgumentParser(description="Render HeMAC episodes to a GIF")
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--policy", default="oracle", choices=["oracle", "llm"],
                    help="oracle = hand-written near-perfect policies (fast, no LLM)")
    ap.add_argument("--targets", type=int, default=None, help="override number of targets")
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default="../hemac_run.gif")
    ap.add_argument("--every", type=int, default=3, help="capture every N agent-steps")
    ap.add_argument("--scale", type=float, default=0.5, help="frame downscale factor")
    args = ap.parse_args(argv)

    s = load_settings(args.config)
    if args.targets is not None:
        s.hemac.n_targets = args.targets
    b, env_s = lazy_load(s.env), getattr(s, s.env)
    kwargs = b.env_kwargs_from_settings(env_s)
    kwargs["render_mode"] = "rgb_array"
    env = b.make_env(kwargs, seed=env_s.seed)
    if args.policy == "oracle":
        policy = oracle_policy(kwargs["area_size"])
    else:
        policy = LLMAgent(s.llm, semantics_lookup=lazy_load(s.env).semantics_for)

    frames: list = []
    totals = []
    with quiet_stdout():
        for _ in range(args.episodes):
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
                if steps % args.every == 0:
                    frames.append(np.asarray(env.render()))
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
