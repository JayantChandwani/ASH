"""Baseline-ladder comparison (Phase 5): B0 / B2 / B4 / B5 across seeds.

Runs every requested arm with identical settings and prints one table:

    python -m ash.compare --arms B0,B2,B4,B5 --seeds 3 --rounds 8 --cycles 60

Arms (research-direction doc §7):
- B0 independent agents   — no sharing at all (`--mode baseline` equivalent)
- B2 shared text memory   — same knowledge flattened to free-text notes
- B4 KG without confidence — same KG, uncertainty stripped at serve time
- B5 KG + confidence      — the proposed method

B0 runs the no-sharing runner directly; B2/B4/B5 share the standard
federation loop and differ only in the server (and, for B2, the extractor).
Output is also teed to ``outputs/compare_<timestamp>.log``.
"""

from __future__ import annotations

import argparse
import contextlib
import statistics
import sys
import time
from pathlib import Path

from ash.baseline import run_baseline
from ash.envs import lazy_load
from ash.fl.simulation.federation import build_clients, run_federation
from ash.fl.simulation.sim_server import NoConfidenceServer, SimServer, TextMemoryServer
from ash.core.agent import LLMAgent
from ash.core.embedder import Embedder
from ash.core.extractor import KGExtractor, TextExtractor
from ash.triple import KINDS
from ash.utils.settings import load_settings

ARMS = {"B0", "B2", "B4", "B5"}
ARM_LABELS = {
    "B0": "independent",
    "B2": "text only",
    "B4": "kg",
    "B5": "kg + confidence",
}


def _run_arm(s, arm: str, rounds: int, seed: int, trace: bool = False, kinds=None):
    """One arm x one seed -> metrics dict comparable across arms."""
    b, env_s = lazy_load(s.env), getattr(s, s.env)
    if arm == "B0":
        policy = lambda _a: LLMAgent(s.llm, semantics_lookup=b.semantics_for)  # noqa: E731
        results = run_baseline(b.env_kwargs_from_settings(env_s), policy("x"),
                               n_episodes=rounds, seed=seed)
        return {"orders": sum(r.orders for r in results),
                "reward": sum(r.total_reward for r in results), "kg": 0,
                "best_frames": [], "best_round": 0,
                "per_round": [{"orders": r.orders, "reward": r.total_reward}
                              for r in results],
                "trace": []}
    env_s.seed = seed
    env = b.make_env(b.env_kwargs_from_settings(env_s), seed=seed)
    clients = build_clients(
        env,
        lambda _agent: LLMAgent(s.llm, semantics_lookup=b.semantics_for),
        extractor=(TextExtractor if arm == "B2" else KGExtractor)(s.llm, s.extraction),
        query_fn=b.obs_query,
    )
    embedder = Embedder(s.llm)
    if arm == "B5":
        server = SimServer(embedder=embedder)
    elif arm == "B4":
        server = NoConfidenceServer(embedder=embedder)
    else:  # B2: plain text memory, no embedder
        server = TextMemoryServer()
    out = run_federation(clients, env, server, rounds=rounds,
                         top_k=s.federation.top_k,
                         trace=trace, frame_every=4 if s.hemac.render else 0,
                         kinds=kinds)
    env.close()
    return {"orders": out["fleet_orders"], "reward": out["fleet_reward"],
            "kg": out["shared_triples"], "best_frames": out["best_frames"],
            "best_round": out["best_round"], "per_round": out["per_round"],
            "trace": out["trace"]}


def compare(s, arms: list[str], seeds: list[int], rounds: int, trace: bool = False,
            kinds=None):
    labels = [ARM_LABELS[a] for a in arms]
    print(f"[compare] arms={', '.join(labels)} policy=llm "
          f"seeds={seeds} rounds={rounds}")
    results: dict[str, dict] = {}
    for arm, label in zip(arms, labels):
        runs = []
        best = None  # (reward, frames, seed, round)
        for seed in seeds:
            out = _run_arm(s, arm, rounds, seed, trace=trace, kinds=kinds)
            runs.append(out)
            traj = " ".join(f"{r['orders']}" for r in out["per_round"])
            print(f"  {label} seed={seed}: orders={out['orders']} "
                  f"reward={out['reward']:.1f} kg={out['kg']} "
                  f"per-round=[{traj}]")
            if trace:
                for i, snap in enumerate(out["trace"], 1):
                    print(f"    -- trace round {i}: {len(snap['shared'])} shared items")
                    for line in snap["shared"]:
                        print(f"       shared: {line}")
                    for agent, ctx in snap["contexts"].items():
                        if ctx:
                            print(f"       {agent} <- {'; '.join(ctx)}")
            if out["best_frames"] and (best is None or out["reward"] > best[0]):
                best = (out["reward"], out["best_frames"], seed, out["best_round"])
        if arm == "B0":
            print("  (independent: no GIF — use ash.utils.visualize)")
        elif best:
            from PIL import Image

            path = Path("outputs") / (
                f"compare_{label.replace('+', '').replace(' ', '_')}_best_seed{best[2]}.gif")
            imgs = [Image.fromarray(f).resize(
                (int(f.shape[1] * 0.6), int(f.shape[0] * 0.6)), Image.Resampling.NEAREST)
                for f in best[1]]
            imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=100, loop=0)
            print(f"  {label} best episode (round {best[3]}) -> {path}")
        orders = [r["orders"] / rounds for r in runs]
        results[arm] = {
            "mean": statistics.mean(orders),
            "std": statistics.stdev(orders) if len(orders) > 1 else 0.0,
            "reward": statistics.mean([r["reward"] for r in runs]),
        }
    print(f"[compare] results ({rounds} rounds per seed, policy=llm)")
    print(f"  {'arm':<16} {'orders/ep (mean±std)':<22} {'reward (mean)':<14}")
    for arm, label in zip(arms, labels):
        r = results[arm]
        print(f"  {label:<16} {r['mean']:>8.1f} ± {r['std']:<10.1f} "
              f"{r['reward']:>10.1f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="ASH baseline-ladder comparison")
    ap.add_argument("--arms", default="B0,B2,B4,B5")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--cycles", type=int, default=None,
                    help="max_cycles per episode (quick runs)")
    ap.add_argument("--trace", action="store_true",
                    help="dump shared KG + injected context per round")
    ap.add_argument("--config", default=None)
    ap.add_argument("--kinds", default=None,
                    help="comma list of knowledge kinds to share (Axis 2): "
                         "environmental, strategic, historical, social")
    args = ap.parse_args(argv)

    arms = [a.strip().upper() for a in args.arms.split(",") if a.strip()]
    unknown = set(arms) - ARMS
    if unknown:
        raise SystemExit(f"unknown arms: {sorted(unknown)} (choose from {sorted(ARMS)})")

    log_dir = Path("outputs")
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / f"compare_{time.strftime('%Y%m%d-%H%M%S')}.log"
    from ash.main import _Tee

    with open(log_path, "w") as log_file, contextlib.redirect_stdout(_Tee(sys.stdout, log_file)):
        print(f"[compare log] {log_path}")
        s = load_settings(args.config)
        if args.cycles is not None:
            getattr(s, s.env).max_cycles = args.cycles
        kinds = tuple(k.strip() for k in args.kinds.split(",")) if args.kinds else None
        if kinds and not set(kinds) <= set(KINDS):
            raise SystemExit(f"unknown kinds: {sorted(set(kinds) - set(KINDS))}")
        compare(s, arms, args.seeds, args.rounds, trace=args.trace, kinds=kinds)


if __name__ == "__main__":
    main()
