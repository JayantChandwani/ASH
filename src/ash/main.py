"""ASH top-level entry point.

Loads settings from a config file and runs either no-sharing episodes
(``--mode baseline``) or the federated knowledge-sharing loop (``--mode fed``).
This is the thin CLI shell; the episode loops live in :mod:`ash.baseline` and
:mod:`ash.fl.simulation.federation`.

Usage:
    python -m ash.main [--config path/to/config.json] [--mode baseline|fed] \
                       [--rounds N] [--episodes N] [--cycles N] [--seed N] [--trace]

Any flag overrides the corresponding value in the config file.
"""

from __future__ import annotations

import argparse
import contextlib
import sys
import time
from pathlib import Path
from typing import TextIO

from ash.baseline import run_baseline
from ash.envs import lazy_load
from ash.fl.simulation.federation import build_clients, run_federation
from ash.fl.simulation.sim_server import SimServer
from ash.core.agent import LLMAgent
from ash.core.embedder import Embedder
from ash.core.extractor import make_extractor
from ash.utils.settings import load_settings


class _Tee(TextIO):
    """Duplicate writes to both the original stream and a log file."""

    def __init__(self, stream: TextIO, log: TextIO):
        self._stream = stream
        self._log = log

    def write(self, s: str) -> int:
        self._stream.write(s)
        self._log.write(s)
        return len(s)

    def flush(self):
        self._stream.flush()
        self._log.flush()


def _baseline(s, n_episodes: int):
    b, env_s = lazy_load(s.env), getattr(s, s.env)
    policy = LLMAgent(s.llm, semantics_lookup=b.semantics_for)
    results = run_baseline(b.env_kwargs_from_settings(env_s), policy,
                           n_episodes, seed=env_s.seed)
    print(f"[baseline] policy=llm episodes={n_episodes}")
    print(f"  orders/epis (mean): {sum(r.orders for r in results) / max(len(results), 1):.3f}")
    print(f"  reward/epis (mean): {sum(r.total_reward for r in results) / max(len(results), 1):.3f}")
    for i, r in enumerate(results):
        print(f"    ep {i + 1}/{n_episodes}: steps={r.steps} orders={r.orders} "
              f"reward={r.total_reward:.1f}")
    return results


def _federation(s, rounds: int, trace: bool = False):
    b, env_s = lazy_load(s.env), getattr(s, s.env)
    env = b.make_env(b.env_kwargs_from_settings(env_s), seed=env_s.seed)
    policy = lambda _agent: LLMAgent(s.llm, semantics_lookup=b.semantics_for)  # noqa: E731
    clients = build_clients(env, policy, extractor=make_extractor(s), query_fn=b.obs_query)
    server = SimServer(embedder=Embedder(s.llm))
    try:
        out = run_federation(clients, env, server, rounds=rounds,
                             top_k=s.federation.top_k, trace=trace)
        print(f"[federated] policy=llm rounds={rounds} agents={len(clients)}")
        for i, r in enumerate(out["per_round"], 1):
            print(f"  round {i}/{rounds}: orders={r['orders']} reward={r['reward']:.1f} "
                  f"kg={r['kg_size']}")
        if trace:
            for i, snap in enumerate(out["trace"], 1):
                print(f"  --- trace round {i} ---")
                for line in snap["shared"]:
                    print(f"    shared: {line}")
                for agent, ctx in snap["contexts"].items():
                    if ctx:
                        print(f"    {agent} <- {', '.join(ctx)}")
                for agent, act in snap["actions"].items():
                    counts = ", ".join(f"{n}:{k}" for k, n in act["counts"].items())
                    print(f"    {agent} actions: {counts}")
                    print(f"      last: {act['last']}")
        print(f"  fleet orders: {out['fleet_orders']}")
        print(f"  fleet reward: {out['fleet_reward']:.1f}")
        print(f"  shared triples: {out['shared_triples']}")
        return out
    finally:
        env.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description="ASH")
    ap.add_argument("--config", default=None, help="path to config.json (default: ash/config.json)")
    ap.add_argument("--log-dir", default=None,
                    help="dir for the run's .log output (default: outputs/)")
    ap.add_argument("--mode", choices=["baseline", "fed"], default="baseline",
                    help="baseline (no sharing) or fed (federated rounds)")
    ap.add_argument("--rounds", type=int, default=None,
                    help="number of federated rounds (fed mode)")
    ap.add_argument("--episodes", type=int, default=None,
                    help="episodes per evaluation (baseline mode)")
    ap.add_argument("--cycles", type=int, default=None,
                    help="max_cycles per episode (use for quick smoke runs)")
    ap.add_argument("--trace", action="store_true",
                    help="dump shared KG + injected context per round (fed mode)")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args(argv)

    s = load_settings(args.config)
    env_s = getattr(s, s.env)
    if args.seed is not None:
        env_s.seed = args.seed
    if args.cycles is not None:
        env_s.max_cycles = args.cycles

    log_dir = args.log_dir or "outputs"
    Path(log_dir).mkdir(exist_ok=True)
    log_path = Path(log_dir) / f"run_{time.strftime('%Y%m%d-%H%M%S')}.log"
    with open(log_path, "w") as log_file, contextlib.redirect_stdout(
        _Tee(sys.stdout, log_file)
    ):
        print(f"[run log] {log_path}")
        if args.mode == "fed":
            rounds = args.rounds if args.rounds is not None else s.federation.rounds
            return _federation(s, rounds, trace=args.trace)
        n_episodes = args.episodes if args.episodes is not None else s.federation.episodes_per_round
        return _baseline(s, n_episodes)


if __name__ == "__main__":
    main()
