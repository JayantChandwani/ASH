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

Fleet metric: total orders of the shared world (same measurement as baseline).
"""

from __future__ import annotations

import numpy as np

from ash.envs import AgentEnv
from ash.fl.simulation.sim_client import SimClient
from ash.fl.simulation.sim_server import SimServer
from ash.utils.quiet import quiet_stdout

ORDER_REWARD = 10.0  # HeMAC: +10 per item found, +25 per delivery


def build_clients(env: AgentEnv, policy_factory, extractor=None, query_fn=None) -> list[SimClient]:
    """One client per agent in the (already-built) shared env.

    ``policy_factory(agent_name)`` returns the policy for that agent. The env,
    extractor, and ``query_fn`` (obs -> retrieval query) are injected by the
    caller — this module depends only on the AgentEnv interface, never on a
    concrete environment adapter.
    """
    return [
        SimClient(agent, env, policy_factory(agent), extractor=extractor, query_fn=query_fn)
        for agent in env.possible_agents
    ]


def run_episode(env: AgentEnv, clients: dict[str, SimClient],
                frames: list | None = None, frame_every: int = 0):
    """One shared-world episode; every step is served by the active agent's client.

    Returns ``(total_reward, steps, orders, truncated)`` for the whole world
    (``truncated`` = episode ended on the agent cycle budget, i.e. survival was
    not cut short by a terminal outcome). Each client privately records its own
    transitions along the way. With ``frames`` and ``frame_every`` set, an RGB
    frame is captured every ``frame_every`` steps.
    """
    env.reset()
    total, steps, orders = 0.0, 0, 0
    if frames is not None and frame_every:
        frames.append(np.asarray(env.render()))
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
        if frames is not None and frame_every and steps % frame_every == 0:
            frames.append(np.asarray(env.render()))
        if t.reward >= ORDER_REWARD:
            orders += 1
    return total, steps, orders, env.truncated

def run_federation(clients: list[SimClient], env: AgentEnv, server: SimServer,
                   rounds: int, top_k: int = 3, trace: bool = False,
                   frame_every: int = 0, kinds: tuple | None = None) -> dict:
    """Run ``rounds`` federated rounds on the shared env; return a metrics summary.

    With ``trace=True``, per-round snapshots of the shared KG and each client's
    injected top-k context are collected under the ``"trace"`` result key.
    With ``frame_every > 0`` (requires an env built with ``render=True``), the
    best episode (highest reward, ties broken by orders) is captured and
    returned under ``"best_frames"`` / ``"best_round"``. ``kinds`` (subset of
    :data:`ash.triple.KINDS`) filters retrieval by knowledge type (Axis 2).
    """
    by_agent = {c.name: c for c in clients}
    per_round = []
    trace_log: list[dict] = []
    fleet_orders = 0
    fleet_reward = 0.0
    best = None  # ((reward, orders), round_idx, frames)
    # query-driven retrieval: each client re-derives its query from the current
    # observation at act time; the server is only reached through ``serve``
    for c in clients:
        c.set_retrieval(lambda query, _serve=server.serve: _serve(query, top_k, kinds))
    with quiet_stdout():
        for _ in range(rounds):
            for c in clients:
                ptrace = getattr(getattr(c, "policy", None), "trace", None)
                if ptrace is not None:
                    ptrace.clear()
            round_frames: list = []
            total, _steps, orders, truncated = run_episode(
                env, by_agent,
                frames=round_frames if frame_every else None, frame_every=frame_every)
            server.aggregate({c.name: c.share() for c in clients})
            per_round.append({
                "orders": orders, "reward": total, "kg_size": len(server.shared),
                "truncated": truncated,
                "orders_per_step": round(orders / _steps, 4) if _steps else 0.0,
            })
            if frame_every:
                key = (total, orders)
                if best is None or key > best[0]:
                    best = (key, len(per_round), round_frames)
            if trace:
                trace_log.append(_trace_round(server, clients))
            fleet_orders += orders
            fleet_reward += total
    return {
        "fleet_orders": fleet_orders,
        "fleet_reward": round(fleet_reward, 3),
        "per_round": per_round,
        "shared_triples": len(server.shared),
        "trace": trace_log,
        "best_frames": best[2] if best else [],
        "best_round": best[1] if best else 0,
    }


def _trace_round(server, clients: list[SimClient]) -> dict:
    """Snapshot the shared KG, injected contexts, and policy action choices."""
    from ash.triple import Triple, merge, render

    raw = getattr(server, "shared", {})
    if isinstance(raw, dict):  # KG servers: (s,p,o) -> confidences
        shared = render([Triple(*key, confidence=merge(confs))
                         for key, confs in raw.items()])
    else:  # text-memory servers: list of notes
        shared = list(raw)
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
        "shared": shared,
        "contexts": {
            c.name: [t if isinstance(t, str) else f"{t.subject} {t.predicate} {t.object}"
                     for t in c.query(c.name)]
            for c in clients
        },
        "actions": actions,
    }
