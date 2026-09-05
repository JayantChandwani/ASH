"""ASH top-level entry point.

Loads settings from a config file (see :mod:`ash.utils.settings`) and runs a
batch of no-sharing episodes with the configured policy. This is the thin CLI
shell; the actual episode/baseline logic lives in :mod:`ash.baseline`.

Usage:
    python -m ash.main [--config path/to/config.json] [--episodes N] \
                       [--policy random|scripted|llm] [--seed N]

Any flag overrides the corresponding value in the config file.
"""

from __future__ import annotations

import argparse

from ash.baseline import _avg, run_baseline
from ash.envs.hemac import env_kwargs_from_settings
from ash.envs.hemac import semantics_for
from ash.fl.simulation.federation import build_clients, run_federation
from ash.fl.simulation.sim_server import SimServer
from ash.llm.llm_adapter import LLMAdapter
from ash.policies import random_policy, scripted_policy
from ash.utils.settings import Settings, load_settings


def _build_policy(s: Settings, policy_name: str):
    if policy_name == "random":
        return random_policy
    if policy_name == "scripted":
        return scripted_policy
    if policy_name == "llm":
        return LLMAdapter(s.llm, semantics_lookup=semantics_for)
    raise ValueError(f"unknown policy kind: {policy_name}")


def _build_role_policy(s: Settings, policy_name: str, role: str):
    """Return a policy for a federated role (a fresh LLM adapter per client)."""
    return _build_policy(s, policy_name)


def _run_baseline(s: Settings, policy_name: str, n_episodes: int):
    env_kwargs = env_kwargs_from_settings(s.env)
    policy = _build_policy(s, policy_name)
    results = run_baseline(env_kwargs, policy, n_episodes, seed=s.env.seed,
                           episode_seconds=s.env.episode_seconds)
    print(f"[baseline] policy={policy_name} episodes={n_episodes}")
    print(f"  orders/hour  (mean): {_avg(results, 'orders_per_hour'):.3f}")
    print(f"  reward/epis  (mean): {_avg(results, 'total_reward'):.3f}")
    for i, r in enumerate(results):
        print(f"    ep {i + 1}/{n_episodes}: steps={r.steps} orders={r.orders} "
              f"orders/h={r.orders_per_hour} reward={r.total_reward:.1f}")
    return results


def _run_federation(s: Settings, policy_name: str, rounds: int, trace: bool = False):
    env, clients = build_clients(s, lambda agent: _build_role_policy(s, policy_name, agent))
    server = SimServer()
    try:
        out = run_federation(clients, env, server, rounds=rounds, top_k=s.federation.top_k,
                             episode_seconds=s.env.episode_seconds, trace=trace)
        print(f"[federated] policy={policy_name} rounds={rounds} agents={len(clients)}")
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
        print(f"  fleet orders/hour: {out['fleet_orders_per_hour']:.3f}")
        print(f"  fleet reward     : {out['fleet_reward']:.1f}")
        print(f"  shared triples   : {out['shared_triples']}")
        return out
    finally:
        env.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description="ASH")
    ap.add_argument("--config", default=None, help="path to config.json (default: ash/config.json)")
    ap.add_argument("--mode", choices=["baseline", "fed"], default="baseline",
                    help="baseline (no sharing) or fed (federated rounds)")
    ap.add_argument("--rounds", type=int, default=None, dest="rounds",
                    help="number of federated rounds (fed mode)")
    ap.add_argument("--episodes", type=int, default=None,
                    help="episodes per evaluation (baseline mode)")
    ap.add_argument("--cycles", type=int, default=None,
                    help="max_cycles per episode; episode_seconds scales with it "
                         "(use for quick smoke runs)")
    ap.add_argument("--policy", choices=["random", "scripted", "llm"], default=None)
    ap.add_argument("--trace", action="store_true",
                    help="dump shared KG + injected context per round (fed mode)")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args(argv)

    s = load_settings(args.config)
    policy_name = args.policy if args.policy is not None else s.policy.kind
    seed = args.seed if args.seed is not None else s.env.seed
    if seed is not None:
        s.env.seed = seed
    if args.cycles is not None:
        s.env.episode_seconds = round(s.env.episode_seconds * args.cycles / s.env.max_cycles, 1)
        s.env.max_cycles = args.cycles

    if args.mode == "fed":
        rounds = args.rounds if args.rounds is not None else s.federation.rounds
        return _run_federation(s, policy_name, rounds, trace=args.trace)

    n_episodes = args.episodes if args.episodes is not None else s.federation.episodes_per_round
    return _run_baseline(s, policy_name, n_episodes)


if __name__ == "__main__":
    main()
