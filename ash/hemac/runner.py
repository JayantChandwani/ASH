"""Episode and protocol runner: the composition point (FEDE_PLAN.md Step 5).

Arms:
  fede         -- server on: episode -> federated round (register/broadcast/train/aggregate)
  independent  -- server off: identical episodes, local-only geometry (no transfer)

Primary metric: orders per episode (targets found; HeMAC accumulates 10/found).
Run via ``python -m ash.main --arm ...`` or import ``run_protocol``.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import torch

from ash.hemac.agent import Agent
from ash.hemac.env import HemacConfig, apply_positions, make_env
from ash.hemac.extractor import RuleExtractor
from ash.fede.client import FedClient
from ash.fede.server import FedServer
from ash.fede.simulation import run_round
from ash.knowledge import KnowledgeGraph, TransE, _nomic
from ash.hemac.strategy import StrategyExtractor

ROLES = ("observer", "drone", "provisioner")


def _pois(cfg: HemacConfig) -> list[tuple[str, float, float]]:
    return [(f"target_{i+1}", float(x), float(y))
            for i, (x, y) in enumerate(cfg.poi_positions or [])]


def _zone(cfg: HemacConfig) -> int | None:
    """Zone grid size: keep a 4x4 grid whatever the map size."""
    return (cfg.area_size[0] // 4 if cfg.area_size[0] % 4 == 0 else None) or None


def _overlap(kgs: dict[str, KnowledgeGraph]) -> float:
    """|entities shared by >=2 clients| / |union| (FEDE_PLAN §6 risk gate)."""
    counts: dict[str, int] = {}
    for kg in kgs.values():
        for e in set(kg.entities):
            counts[e] = counts.get(e, 0) + 1
    union = len(counts)
    shared = sum(1 for c in counts.values() if c >= 2)
    return shared / union if union else 0.0


def run_episode(env, agents: dict, extractor: RuleExtractor,
                kgs: dict[str, KnowledgeGraph],
                strategy: StrategyExtractor | None = None) -> dict:
    """One HeMAC episode; each agent acts via LLM with its role's recalled knowledge.

    Orders are counted from ``global_reward`` *deltas*: HeMAC resets the
    accumulator at the start of every cycle (HeMAC.py:435) and broadcasts it
    to all agents, so the end-of-episode value only holds the last cycle.
    ``strategy`` (optional): appends strategic triples extracted from the
    acting client's own outcome transitions before they enter its KG.
    """
    inner = env.unwrapped.env
    prev, orders, total_reward = 0.0, 0, 0.0
    for agent_name in env.agent_iter():
        obs, reward, term, trunc, _ = env.last()
        if term or trunc:
            env.step(None)
            continue
        role = agent_name.split("_")[0]
        triples = extractor.extract(role, agent_name, obs, info=info)
        if strategy is not None:
            triples += strategy.update(role, agent_name, obs, float(inner.global_reward))
        kgs[role].add(triples)
        env.step(agents[agent_name].decide(obs, kgs[role].recall(triples),
                                           info=info))
        cur = float(inner.global_reward)
        if cur > prev:                       # +10 per found target (rescue off)
            orders += int(round((cur - prev) / 10))
        prev = cur
        total_reward += float(reward)
    return {"orders": orders, "reward": round(total_reward, 1)}


def _local_round(kgs: dict[str, KnowledgeGraph], epochs: int) -> dict[str, list[float]]:
    """Independent-arm update: local-only geometry, no aggregation.

    Registry covers own entities only; already-trained rows are preserved
    when new entities append (same FedE machinery, minus the server).
    """
    losses: dict[str, list[float]] = {}
    for role, kg in kgs.items():
        reg = {e: i for i, e in enumerate(kg.entities)}
        r = TransE(1, 1).embedding_range
        E = torch.empty(len(reg), kg.hidden_dim).uniform_(-r, r)
        if kg.model is not None:
            for name, old_row in kg.ids.items():
                if name in reg:
                    E[reg[name]] = kg.model.ent.data[old_row].detach()
        kg.pull(E, reg)
        losses[role] = kg.train(epochs=epochs)
    return losses


def run_protocol(cfg: HemacConfig, arm: str = "fede", seeds: int = 5,
                 rounds: int = 10, local_epochs: int = 5, seed0: int = 0,
                 out_dir: str | Path = "outputs", strategy_on: bool = False,
                 share_lexicon: bool = False, temperature: float = 0.6,
                 typed: bool = True, model: str | None = None,
                 embed_fn=_nomic) -> dict:
    """seeds x rounds protocol; one episode per round; results -> JSON + stdout.

    ``strategy_on``: extract strategic triples from own transitions (local).
    ``share_lexicon``: additionally share the strategic verb rows (fede arm
    only; independent has no server). ``temperature``: LLM sampling temp for
    the agents. ``embed_fn``: entity-name embedder for synonymy edges
    (default live nomic; None = offline, no synonymy edges).
    Flags off -> bit-identical to the frozen protocol.
    """
    assert arm in ("fede", "independent"), arm
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    t0 = time.time()
    path = out_dir / f"protocol_{arm}_{seeds}s_{rounds}r_{int(t0)}.json"

    def snapshot() -> dict:
        return {
            "arm": arm, "seeds": seeds, "rounds": rounds,
            "local_epochs": local_epochs, "wall_s": round(time.time() - t0, 1),
            "partial": len(results) < seeds,
            "mean_orders": sum(r["mean_orders"] for r in results) / len(results),
            "runs": results,
        }

    for s in range(seeds):
        seed = seed0 + s
        torch.manual_seed(seed)
        kgs = {r: KnowledgeGraph(embed_fn=embed_fn) for r in ROLES}
        clients = [FedClient(r, kg) for r, kg in kgs.items()]
        server = FedServer()
        extractor = RuleExtractor(pois=_pois(cfg), zone=_zone(cfg))
        strategy = StrategyExtractor() if strategy_on else None
        env = make_env(cfg)
        agents = {name: Agent(name, model=model, temperature=temperature, typed=typed)
                  for name in env.agents}
        round_logs = []

        for rd in range(rounds):
            env.reset(seed=seed * 1000 + rd)
            apply_positions(env, cfg)
            ep = run_episode(env, agents, extractor, kgs, strategy)
            if arm == "fede":
                losses = run_round(server, clients, local_epochs=local_epochs,
                                   share_lexicon=share_lexicon)
                registry = len(server.registry)
            else:
                losses = _local_round(kgs, local_epochs)
                registry = sum(len(kg.entities) for kg in kgs.values())
            log = {**ep, "round": rd, "registry": registry,
                   "overlap": round(_overlap(kgs), 3),
                   "triples": {r: len(kg.triples) for r, kg in kgs.items()},
                   "fallbacks": sum(a.fallbacks for a in agents.values()),
                   "loss": {r: round(v[-1], 3) if v else None
                            for r, v in losses.items()}}
            round_logs.append(log)
            print(f"  seed {seed} round {rd}: orders={ep['orders']} "
                  f"reward={ep['reward']} registry={registry} "
                  f"overlap={log['overlap']:.2f} fallbacks={log['fallbacks']}")
        env.close()
        orders = [r["orders"] for r in round_logs]
        results.append({"seed": seed, "arm": arm, "orders": orders,
                        "mean_orders": sum(orders) / len(orders),
                        "rounds": round_logs})
        path.write_text(json.dumps(snapshot(), indent=2))    # checkpoint per seed
        print(f"seed {seed} done: mean orders {results[-1]['mean_orders']:.2f}")

    summary = snapshot()
    print(f"\n{arm}: mean orders/episode = {summary['mean_orders']:.2f} "
          f"over {seeds} seeds x {rounds} rounds ({summary['wall_s']}s) -> {path}")
    return summary


if __name__ == "__main__":
    print("use `python -m ash.main` (protocol CLI)")
