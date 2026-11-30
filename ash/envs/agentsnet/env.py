from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, cast

import networkx as nx

from ash.probes import UNKNOWN, Question, lines_naming, pick

SCOUT = "scout"
COMMITTER = "committer"
SOLO = "solo"
ROLES: tuple[str, ...] = (SCOUT, COMMITTER)


@dataclass
class EnvConfig:
    task: str = "vertex_cover"
    graph_model: str = "ws"
    graph_size: int = 8
    graph_index: int = 0
    seed: int = 42
    split: bool = True


def load_graph(cfg: EnvConfig) -> nx.Graph:
    from datasets import load_dataset
    from networkx.readwrite import json_graph

    rows = cast(Any, load_dataset("disco-eth/AgentsNet", split="train"))
    where = f"{cfg.graph_model}_{cfg.graph_size}_{cfg.graph_index}"
    for row in rows:
        if row["graph_generator"] == cfg.graph_model and row["num_nodes"] == cfg.graph_size \
                and row["index"] == cfg.graph_index:
            try:
                data = json.loads(row["graph"])["graph"]
            except (KeyError, json.JSONDecodeError) as err:
                raise ValueError(f"malformed graph row: {where}") from err
            return json_graph.node_link_graph(data, edges="links")
    raise ValueError(f"graph not found: {where}")


class GraphTaskEnv(ABC):

    def __init__(self, cfg: EnvConfig, rounds: int = 1, local_epochs: int = 1,
                 graph: nx.Graph | None = None):
        self.cfg = cfg
        self.graph = graph if graph is not None else load_graph(cfg)
        if sorted(self.graph.nodes) != list(range(self.graph.number_of_nodes())):
            raise ValueError("graph node ids must be 0..n-1")
        self.nodes: list[str] = [str(self.graph.nodes[n]["name"])
                                 for n in sorted(self.graph.nodes)]
        self.node_of: dict[str, int] = {str(self.graph.nodes[n]["name"]): n
                                        for n in self.graph.nodes}
        self.rounds = rounds
        self.split = cfg.split
        self.roles: tuple[str, ...] = ROLES if self.split else (SOLO,)
        self.local_epochs = local_epochs if self.split else local_epochs * len(ROLES)
        self.budget = rounds * self.local_epochs
        offered = dict(self.prompts_for())
        self.prompts = {r: offered[r] for r in self.roles} if self.split else {
            SOLO: offered.get(SOLO) or "\n\n".join(offered[r] for r in ROLES if r in offered)}
        self.used = dict.fromkeys(self.roles, 0)
        self.rejected = 0
        self.answers: dict[str, str | None] = dict.fromkeys(self.nodes)
        self.last_inspection: dict[str, list[str]] | None = None
        self.inspected: set[str] = set()
        self.inspected_by: dict[str, set[str]] = {role: set() for role in self.roles}
        self._shared_inspected: set[str] = set()
        self._probe_pairs: list[tuple[str, str]] = []
        self._probe_seed = 0

    @abstractmethod
    def prompts_for(self) -> dict[str, str]: ...

    @abstractmethod
    def values(self) -> list[str]: ...

    def neighbors_of(self, name: str) -> list[str]:
        return [self.graph.nodes[i]["name"]
                for i in self.graph.neighbors(self.node_of[name])]

    def evidence(self, question: Question, text: str) -> bool | None:
        if question.answer != "yes" or len(question.terms) < 2:
            return None
        return any("connected_to" in line for line in lines_naming(text, *question.terms[:2]))

    @abstractmethod
    def score(self) -> float: ...

    def breakdown(self) -> dict:
        return {}

    def remaining(self, agent: str) -> int:
        return self.budget - self.used[agent]

    def observe(self, agent: str) -> dict:
        if agent == SCOUT:
            return {"agent": SCOUT, "terms": list(self.nodes),
                    "inspected": self.last_inspection, "score": self.score()}
        if agent == COMMITTER:
            return {"agent": COMMITTER, "terms": list(self.nodes),
                    "answers": dict(self.answers)}
        if agent == SOLO:
            return {"agent": SOLO, "terms": list(self.nodes),
                    "inspected": self.last_inspection, "answers": dict(self.answers),
                    "score": self.score()}
        raise ValueError(f"unknown agent {agent!r}")

    def action_schema(self, agent: str) -> dict:
        if agent == SOLO:
            return {"anyOf": [self.action_schema(SCOUT), self.action_schema(COMMITTER)]}
        if agent == SCOUT:
            return {"type": "object",
                    "properties": {"inspect": {"type": "string", "enum": list(self.nodes)}},
                    "required": ["inspect"], "additionalProperties": False}
        if agent == COMMITTER:
            return {"type": "object",
                    "properties": {"set": {"type": "string", "enum": list(self.nodes)},
                                   "to": {"type": "string", "enum": self.values()}},
                    "required": ["set", "to"], "additionalProperties": False}
        raise ValueError(f"unknown agent {agent!r}")

    def _inspect(self, node: Any) -> bool:
        if node not in self.node_of:
            return False
        self.last_inspection = {node: self.neighbors_of(node)}
        self.inspected.add(node)
        return True

    def prepare_probes(self, seed: int) -> None:
        names = list(self.nodes)
        self._probe_seed = seed
        self._probe_pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]

    def mark_shared(self) -> None:
        self._shared_inspected = set(self.inspected)

    def _adjacent(self, u: str, v: str) -> bool:
        return self.graph.has_edge(self.node_of[u], self.node_of[v])

    def probe(self, index: int, role: str | None = None) -> Question | None:
        known = (self.inspected if role is None
                 else self._shared_inspected | self.inspected_by.get(role, set()))
        seen = [p for p in self._probe_pairs if p[0] in known or p[1] in known]
        pools = [[p for p in seen if self._adjacent(*p)],
                 [p for p in seen if not self._adjacent(*p)],
                 [p for p in self._probe_pairs if p not in seen]]
        chosen = pick(pools, index, self._probe_seed)
        if chosen is None:
            return None
        u, v = chosen
        return Question(f"Are {u} and {v} neighbours?", ("yes", "no", UNKNOWN),
                        "yes" if self._adjacent(u, v) else "no", chosen in seen, terms=(u, v))

    @property
    def probe_count(self) -> int:
        return len(self._probe_pairs)

    def _answer(self, node: Any, value: Any) -> bool:
        if node not in self.node_of or value not in self.values():
            return False
        self.answers[node] = value
        return True

    def act(self, agent: str, action: Any) -> bool:
        if agent not in self.used or not isinstance(action, dict) \
                or self.used[agent] >= self.budget:
            self.rejected += 1
            return False
        if agent == SCOUT:
            done = self._inspect(action.get("inspect") if set(action) == {"inspect"} else None)
        elif agent == COMMITTER:
            done = self._answer(action.get("set") if set(action) == {"set", "to"} else None,
                                action.get("to"))
        elif set(action) == {"inspect"}:
            done = self._inspect(action["inspect"])
        elif set(action) == {"set", "to"}:
            done = self._answer(action["set"], action["to"])
        else:
            done = False
        if not done:
            self.rejected += 1
            return False
        if set(action) == {"inspect"}:
            self.inspected_by.setdefault(agent, set()).add(action["inspect"])
        self.used[agent] += 1
        return True
