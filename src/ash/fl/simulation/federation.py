"""Federated round loop for the in-process simulation.

ONE shared environment, ONE client per agent. This matches the RFC's warehouse
scenario: all roles act in the same world, so cross-role coupling (routing ->
battery -> orders) is real, and the fleet metric is directly comparable to the
no-sharing baseline.

Each round:
    run_episode(env, clients)    # shared-world episode; each agent served by
                                 # its own client (act + private record)
    server.aggregate(shared)     # dedup + conflict-resolve -> global KG
    for c: c.set_shared_context( # RAG pull
        server.serve(c.name, top_k))

Fleet metric: orders/hour of the shared world (same measurement as baseline).
"""

from __future__ import annotations

from ash.baseline import _quiet_hemac
from ash.envs import AgentEnv
from ash.fl.simulation.sim_client import SimClient
from ash.fl.simulation.sim_server import SimServer

ORDER_REWARD = 10.0  # HeMAC: +10 per item found, +25 per delivery


def build_clients(settings, policy_factory) -> tuple[AgentEnv, list[SimClient]]:
    """Build ONE shared env and one client per agent in it.

    ``policy_factory(agent_name)`` returns the policy for that agent. The
    extractor (rule/LLM) is chosen from ``settings.extraction``. Returns
    ``(env, clients)``; the caller owns and closes the env.
    """
    from ash.envs.hemac import env_kwargs_from_settings, make_env
    from ash.llm.extractor import make_extractor

    env = make_env(env_kwargs_from_settings(settings.env), seed=settings.env.seed)
    extractor = make_extractor(settings)
    clients = [
        SimClient(agent, env, policy_factory(agent), extractor=extractor)
        for agent in env.possible_agents
    ]
    return env, clients


def run_episode(env: AgentEnv, clients: dict[str, SimClient]) -> tuple[float, int, int]:
    """One shared-world episode; every step is served by the active agent's client.

    Returns ``(total_reward, steps, orders)`` for the whole world. Each client
    privately records its own transitions along the way.
    """
    env.reset()
    total, steps, orders = 0.0, 0, 0
    while True:
        cur = env.next()
        if cur is None:
            break
        agent, obs = cur
        client = clients[agent]
        t = env.step(client.act(obs, agent))
        client.record(t)
        total += t.reward
        steps += 1
        if t.reward >= ORDER_REWARD:
            orders += 1
    return total, steps, orders


def run_federation(clients: list[SimClient], env: AgentEnv, server: SimServer,
                   rounds: int, top_k: int = 3, episode_seconds: float = 300.0,
                   trace: bool = False) -> dict:
    """Run ``rounds`` federated rounds on the shared env; return a metrics summary.

    With ``trace=True``, per-round snapshots of the shared KG and each client's
    injected top-k context are collected under the ``"trace"`` result key.
    """
    by_agent = {c.name: c for c in clients}
    per_round = []
    trace_log: list[dict] = []
    fleet_orders = 0
    fleet_reward = 0.0
    with _quiet_hemac():
        for _ in range(rounds):
            for c in clients:
                trace = getattr(getattr(c, "policy", None), "trace", None)
                if trace is not None:
                    trace.clear()
            total, _steps, orders = run_episode(env, by_agent)
            server.aggregate({c.name: c.share() for c in clients})
            for c in clients:
                # crude structural pre-filter: query the shared KG by agent name
                c.set_shared_context(server.serve(c.name, top_k))
            per_round.append({"orders": orders, "reward": total, "kg_size": len(server.shared)})
            if trace:
                trace_log.append(_trace_round(server, clients))
            fleet_orders += orders
            fleet_reward += total
    return {
        "fleet_orders_per_hour": round(_per_hour(fleet_orders, rounds, episode_seconds), 3),
        "fleet_reward": round(fleet_reward, 3),
        "per_round": per_round,
        "shared_triples": len(server.shared),
        "trace": trace_log,
    }


def _trace_round(server: SimServer, clients: list[SimClient]) -> dict:
    """Snapshot the shared KG, injected contexts, and policy action choices."""
    from ash.triple import Triple, merge, render

    shared = [Triple(*key, confidence=merge(confs)) for key, confs in server.shared.items()]
    actions: dict[str, dict] = {}
    for c in clients:
        trace = getattr(getattr(c, "policy", None), "trace", None)
        if trace:
            from collections import Counter

            counts = Counter(trace)
            actions[c.name] = {
                "counts": dict(counts.most_common()),
                "last": trace[-3:],
            }
    return {
        "shared": render(shared),
        "contexts": {
            c.name: [f"{t.subject} {t.predicate} {t.object}" for t in c.query(c.name)]
            for c in clients
        },
        "actions": actions,
    }


def _per_hour(orders: int, episodes: int, episode_seconds: float) -> float:
    hours = (episodes * episode_seconds) / 3600.0
    return orders / hours if hours > 0 else 0.0
