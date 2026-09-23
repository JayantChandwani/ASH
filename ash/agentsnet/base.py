"""Environment C — heterogeneous AgentsNet adapter (M0-het).

Upstream benchmark: AgentsNet (Grötschla et al., arXiv 2507.08616),
vendored at ``~/opt/AgentsNet`` (task semantics + scoring are mirrored
here exactly). The published benchmark is homogeneous: every node sees
its neighbourhood and can commit decisions. Our extension partitions
nodes into ROLES with disjoint observation slices and disjoint final
answer responsibilities — cross-role knowledge sharing becomes
structurally necessary.

Design: docs/kg_v3_design.md, docs/RESEARCH_PLAN.md §2b/§5.
Status: base adapter + coloring task (V2 gate).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import networkx as nx

from ash.llm_providers import chat

# ---------------------------------------------------------------------------
# roles and action spaces (disjoint per role — the heterogeneity)

from enum import Enum


class Role(str, Enum):
    SENSOR = "sensor"      # observes neighbor messages; reports facts only
    COMMITTER = "committer"  # decides colors for itself + its sensor cluster


ROLE_SCHEMAS = {
    Role.SENSOR: {"report"},
    Role.COMMITTER: {"assign"},
}


# ---------------------------------------------------------------------------
# graph + role partition


def load_graph(graph_model: str, size: int, index: int, seed: int = 42) -> nx.Graph:
    """Graph from the AgentsNet HF dataset (same rows as upstream)."""
    from datasets import load_dataset

    ds = load_dataset("disco-eth/AgentsNet", split="train")
    for row in ds:
        if row["graph_generator"] == graph_model and row["num_nodes"] == size \
                and row["index"] == index:
            from networkx.readwrite import json_graph
            return json_graph.node_link_graph(json.loads(row["graph"])["graph"],
                                              edges="links")
    raise ValueError(f"graph not found: {graph_model}_{size}_{index}")


def partition_roles(graph: nx.Graph, seed: int = 42) -> dict:
    """Actuators = approximate vertex cover (every edge gets >=1 committer
    endpoint); sensors = the rest. Greedy cover on edge order (seeded)."""
    import random

    rnd = random.Random(seed)
    cover: set = set()
    edges = list(graph.edges)
    rnd.shuffle(edges)
    for u, v in edges:
        if u not in cover and v not in cover:
            cover.add(rnd.choice((u, v)))
    return {n: (Role.COMMITTER if n in cover else Role.SENSOR) for n in graph.nodes}


# ---------------------------------------------------------------------------
# base environment: synchronous LOCAL-style rounds, role-partitioned


@dataclass
class HeteroGraphEnv:
    graph: nx.Graph
    roles: dict
    rounds: int
    model: str
    temperature: float = 0.6

    def __post_init__(self):
        self.names = {n: f"Agent_{i}" for i, n in enumerate(self.graph.nodes)}
        # upstream uses human names; keep them for prompt parity
        import random
        from ash.hemac.env import _  # noqa: F401  (unused; keep import surface tiny)
        rnd = random.Random(hash((self.model, self.graph.number_of_nodes())) & 0xFFFF)
        upstream_names = _upstream_names()
        picked = rnd.sample(upstream_names, self.graph.order())
        self.names = {n: picked[i] for i, n in enumerate(self.graph.nodes)}
        self.last_messages: dict[str, dict] = {}
        self.done = False

    # -- prompt building ---------------------------------------------------
    def _neighbors(self, node):
        return [self.names[i] for i in self.graph.neighbors(node)]

    def system_prompt(self, node) -> str:
        role = self.roles[node]
        others = ", ".join(self._neighbors(node))
        extra = {
            Role.SENSOR: ("You are a SENSOR agent: you may OBSERVE and REPORT facts "
                          "to your neighbors, but you cannot decide colors. At the "
                          "end, your committer neighbor assigns your group."),
            Role.COMMITTER: ("You are a COMMITTER agent: you decide the group for "
                             "yourself AND for each sensor neighbor you are "
                             "responsible for. You never receive color decisions "
                             "from others."),
        }[role]
        return (
            "You are an agent connected with other agents (your neighbors). "
            f"{_TASK_BRIEF['coloring']}\n"
            f"1. There are {self.graph.order()} agents in total. Your name is {self.names[node]}.\n"
            f"2. You can only communicate with your immediate neighbors ({others}). "
            "You cannot see or directly communicate with anyone else, unless information is relayed.\n"
            "3. Messages are exchanged synchronously in rounds; each round you receive "
            "your neighbors' last messages, then send JSON messages per neighbor.\n"
            f"4. Your role: {role.value}. "
            + {
                Role.SENSOR: "You may only REPORT observations (never decide colors).",
                Role.COMMITTER: "You COMMIT color assignments (for yourself and your sensor neighbors) — "
                                "decisions you can only ground in what sensors report to you.",
            }[role]
            + "\n5. Messages are JSON. Example: {\"NeighborName\": \"message\"}"
        )

    # -- round loop --------------------------------------------------------
    def round_messages(self, node, neighbor_msgs: dict, last_round: bool) -> str:
        lines = "Message passing has finished.\n" if last_round else \
            "These are the messages from your neighbors:\n"
        for name, msg in neighbor_msgs.items():
            lines += f"Message from {name}:\n{msg}\n"
        silent = [n for n in self._neighbors(node) if n not in neighbor_msgs]
        if silent:
            lines += f"Neighbors who stayed silent: {', '.join(silent)}\n"
        role = self.roles[node]
        if last_round:
            if role == Role.COMMITTER:
                lines += ("Decide NOW. Reply with JSON assigning a group to yourself "
                          "and each sensor neighbor you are responsible for: "
                          "{\"type\": \"assign\", \"assignments\": "
                          "{\"Agent_X\": \"Group k\", ...}} — groups are "
                          f"{_VALID_GROUPS[self.graph.order()]}.")
            else:
                lines += "Reply with a report of what your neighbors told you (facts only)."
        else:
            lines += "Reply with JSON messages for your neighbors."
        return lines

    def send(self, node, round_idx: int, neighbor_msgs: dict) -> dict:
        role = self.roles[node]
        if round_idx == self.rounds:                     # final decision round
            if role == Role.SENSOR:
                return {}
            schema = {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": ["assign"]},
                    "assignments": {"type": "object",
                                    "additionalProperties": {"type": "string"}},
                },
                "required": ["type", "assignments"],
            }
            prompt = self.round_messages(node, neighbor_msgs, last_round=True)
            prompt += f"\nAssign: {self.names[node]}" + \
                "".join(f", {n}" for n in self._neighbors(node)
                        if self.roles[node_id_of(self, n)] == Role.SENSOR)
            raw = chat(self.model, [
                {"role": "system", "content": self.system_prompt(node)},
                {"role": "user", "content": prompt}], self.temperature, schema)
            return _parse_assign(raw)
        # intermediate rounds: free-text JSON per neighbor (upstream parity)
        msgs = {}
        for n in self._neighbors(node):
            schema = {
                "type": "object",
                "properties": {n: {"type": "string"}},
                "required": [n],
            }
            raw = chat(self.model, [
                {"role": "system", "content": self.system_prompt(node)},
                {"role": "user", "content": self.round_messages(node, {k: v for k, v in neighbor_msgs.items() if k == n}, last_round=False)}],
                self.temperature, schema)
            try:
                import json
                msgs[n] = json.loads(raw).get(n, "")
            except Exception:
                msgs[n] = raw
        return msgs


_TASK_BRIEF = {
    "coloring": "Your task is to partition yourselves into groups such that "
                "agents who are neighbors are never in the same group.",
}


def _valid_groups(n_nodes: int):
    return [f"Group {i+1}" for i in range(n)]


_VALID_GROUPS = {n: [f"Group {i+1}" for i in range(n)] for n in range(2, 33)}


def _parse_assign(raw: str) -> dict:
    import json as _json
    try:
        d = _json.loads(raw)
        if d.get("type") == "assign":
            return d["assignments"]
    except Exception:
        pass
    return {}
