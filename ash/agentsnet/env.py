"""Environment C — heterogeneous AgentsNet adapter (M0-het).

Upstream benchmark: AgentsNet (Grötschla et al., arXiv 2507.08616),
vendored at ``~/opt/AgentsNet`` — task semantics and scoring mirrored
exactly. The published benchmark is homogeneous (every node observes its
neighbourhood and commits decisions). Our extension partitions nodes into
ROLES with disjoint final-answer responsibilities:

  SENSOR     observes neighbor messages, reports facts; never decides.
  COMMITTER  decides colors for itself AND its adjacent sensor cluster;
             decisions must be grounded in what sensors report.

Role partition: COMMITTERs = greedy vertex cover, so every edge has
exactly one deciding endpoint — knowledge flow across the role boundary
is structurally necessary for any valid solution.

Design: docs/kg_v3_design.md, docs/RESEARCH_PLAN.md §2b/§5.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from enum import Enum

import networkx as nx

from ash.llm_providers import chat as _provider_chat


class Role(str, Enum):
    SENSOR = "sensor"        # observes + reports; never decides
    COMMITTER = "committer"  # decides for itself + its sensor cluster


def valid_groups(n_colors: int) -> list[str]:
    return [f"Group {i+1}" for i in range(n_colors)]


def load_graph(graph_model: str, size: int, index: int) -> nx.Graph:
    """Graph from the AgentsNet HF dataset (same rows as upstream main.py)."""
    from datasets import load_dataset
    from networkx.readwrite import json_graph

    ds = load_dataset("disco-eth/AgentsNet", split="train")
    for row in ds:
        if row["graph_generator"] == graph_model and row["num_nodes"] == size \
                and row["index"] == index:
            return json_graph.node_link_graph(
                json.loads(row["graph"])["graph"], edges="links")
    raise ValueError(f"graph not found: {graph_model}_{size}_{index}")


def partition_roles(graph: nx.Graph, seed: int = 42) -> dict[int, Role]:
    """COMMITTERs = greedy vertex cover (seeded edge order) so every edge
    has >=1 committer endpoint; SENSORs = the rest."""
    rnd = random.Random(seed)
    cover: set = set()
    edges = list(graph.edges)
    rnd.shuffle(edges)
    for u, v in edges:
        if u not in cover and v not in cover:
            cover.add(rnd.choice((u, v)))
    return {n: (Role.COMMITTER if n in cover else Role.SENSOR) for n in graph.nodes}


@dataclass
class EnvConfig:
    task: str = "coloring"
    graph_model: str = "ws"
    graph_size: int = 8
    graph_index: int = 0
    rounds: int = 4
    seed: int = 42
    model: str = "Qwen/Qwen2.5-7B-Instruct"
    temperature: float = 0.6


_NAMES = [
    "Tyler", "Amber", "Cheryl", "Judy", "Samantha", "Jessica", "Zachary",
    "Ashley", "Michael", "Sarah", "David", "Emily", "James", "Karen",
    "Robert", "Linda", "William", "Elizabeth", "Richard", "Maria", "Thomas",
    "Nancy", "Daniel", "Betty", "Mark", "Susan", "Anthony", "Margaret",
    "Donald", "Sandra", "Steven", "Carol",
]


class HeteroGraphEnv:
    """Synchronous LOCAL-style rounds over a role-partitioned agent graph.

    The knowledge-sharing seam lives here: sensors observe, committers
    decide; only messages flow between them (no hidden channels). Task
    subclasses provide prompts, final-answer schemas, and scoring.
    """

    def __init__(self, cfg: EnvConfig):
        self.cfg = cfg
        self.graph = load_graph(cfg.graph_model, cfg.graph_size, cfg.graph_index)
        self.roles = partition_roles(self.graph, cfg.seed)
        self.names = {n: _NAMES[(cfg.seed + i) % len(_NAMES)]
                      for i, n in enumerate(self.graph.nodes)}
        self._node_of_name = {v: k for k, v in self.names.items()}
        self.n_colors = max(dict(self.graph.degree()).values()) + 1
        self.last_messages: dict[str, dict[str, str]] = {}  # recipient -> sender -> msg
        self.final_replies: dict = {}
        self.fallbacks = 0
        self.parse_failures = 0
        self.round_idx = 0
        self.done = False

    # -- naming / topology ---------------------------------------------------
    def name(self, node) -> str:
        return self.names[node]

    def node_of(self, name: str):
        return self._node_of_name[name]

    def neighbors(self, node) -> list[str]:
        """Neighbour NAMES of a node."""
        return [self.names[i] for i in self.graph.neighbors(node)]

    def cluster(self, node) -> list[str]:
        """COMMITTER's decision cluster: itself + adjacent SENSOR names."""
        return [self.name(node)] + [
            self.names[i] for i in self.graph.neighbors(node)
            if self.roles[i] == Role.SENSOR]

    # -- prompts (task subclasses override the first two) -----------------------
    def system_prompt(self, node) -> str:
        raise NotImplementedError

    def round_prompt(self, node, incoming: dict[str, str], last: bool) -> str:
        lines = ("Message passing has finished.\n" if last
                 else "These are the messages from your neighbors:\n")
        for name, msg in incoming.items():
            lines += f"Message from {name}:\n{msg}\n"
        silent = [n for n in self.neighbors(node) if n not in incoming]
        if silent:
            lines += f"Neighbors who stayed silent this round: {', '.join(silent)}\n"
        if not last:
            left = self.cfg.rounds - self.round_idx + 1
            lines += (f"Reply with JSON messages for your neighbors. You have "
                      f"{left} round(s) of communication left.")
        return lines

    # -- schemas (per round / role) -------------------------------------------
    def chat_schema(self, node, final: bool) -> dict:
        if final:
            if self.roles[node] == Role.COMMITTER:
                return {"type": "object",
                        "properties": {
                            "type": {"type": "string", "enum": ["assign"]},
                            "assignments": {
                                "type": "object",
                                "additionalProperties": {"type": "string"}},
                        },
                        "required": ["type", "assignments"]}
            return {"type": "object",
                    "properties": {
                        "type": {"type": "string", "enum": ["report"]},
                        "observation": {"type": "string"}},
                    "required": ["type", "observation"]}
        neighbor_names = self.neighbors(node)
        return {"type": "object",
                "properties": {n: {"type": "string"} for n in neighbor_names},
                "required": neighbor_names}

    def final_instructions(self, node) -> str:
        """Extra prompt appended on the final round (role/task-specific)."""
        if self.roles[node] == Role.COMMITTER:
            return (f"Decide NOW. Reply with JSON assigning a group to yourself "
                    f"and every sensor neighbor you are responsible for "
                    f"({', '.join(self.cluster(node))}): {{\"type\": \"assign\", "
                    "\"assignments\": {\"<AgentName>\": \"Group k\", ...}}. "
                    f"Valid groups: {valid_groups(self.n_colors)}. Neighboring "
                    "agents must never share a group.")
        return ("Reply with a JSON report of the facts you gathered "
                "(you do not decide colors).")

    # -- one synchronous round -------------------------------------------------
    def call(self, node, incoming: dict[str, str], final: bool) -> dict:
        """One LLM call for one agent."""
        user = self.round_prompt(node, incoming, final)
        if final:
            user += self.final_instructions(node)
        raw = _provider_chat(self.cfg.model, [
            {"role": "system", "content": self.system_prompt(node)},
            {"role": "user", "content": user}], self.cfg.temperature,
            self.chat_schema(node, final))
        try:
            return json.loads(raw)
        except Exception:
            self.parse_failures += 1
            return {}

    def route(self, sent: dict) -> dict[str, dict[str, str]]:
        """{node: {neighbor_name: msg}} -> {recipient_name: {sender_name: msg}}"""
        by_recipient: dict[str, dict[str, str]] = {}
        for node, payload in sent.items():
            for neighbor, msg in payload.items():
                if neighbor in self._node_of_name:     # neighbour names only
                    by_recipient.setdefault(neighbor, {})[self.names[node]] = msg
        return by_recipient

    def step(self, final: bool = False) -> dict:
        """One synchronous round: every agent acts; messages route onward."""
        sent: dict = {}
        for node in self.graph.nodes:
            incoming = self.last_messages.get(self.names[node], {})
            reply = self.call(node, incoming, final)
            if reply:
                sent[node] = reply
            if final:
                self.final_replies[node] = reply
        self.last_messages = self.route(sent)
        self.round_idx += 1
        if final:
            self.done = True
        return self.last_messages

    def run(self) -> dict:
        """Bootstrap -> message rounds -> final decision round."""
        self.final_replies = {}
        self.step()                                    # bootstrap: first messages
        for _ in range(self.cfg.rounds - 1):
            self.step()
        final_state = self.step(final=True)            # decisions + reports
        return final_state

    # -- task hooks (overridden per task) ---------------------------------------
    def collect_answers(self) -> dict[str, str]:
        raise NotImplementedError

    def score(self, answers: dict[str, str]) -> float:
        raise NotImplementedError
