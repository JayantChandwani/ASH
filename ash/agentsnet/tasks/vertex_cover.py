from __future__ import annotations

import networkx as nx

from ash.agentsnet.env import COMMITTER, ROLES, SCOUT, EnvConfig, load_graph

YES, NO = "Yes", "No"

SCOUT_PROMPT = (
    "You are the Scout. You cannot change any answer, and you never see what "
    "any node's answer is. Your only action is to inspect one node, which "
    "reveals that node's neighbours.\n"
    "You are the only agent told the current score.\n"
    "No other agent can see an edge, so the edges you publish are how the team "
    "learns the graph. Prefer inspecting nodes whose neighbours are still "
    "unknown.\n"
    'Reply with JSON: {"inspect": "<node name>"}.'
)

COMMITTER_PROMPT = (
    "You are the Committer. You decide whether each node is a coordinator: "
    '"Yes" or "No". You can see every answer so far. You cannot see any edge, '
    "and you are never told the score.\n"
    "The rule: every edge must have at least one coordinator endpoint, and "
    "every coordinator must have at least one neighbour that is not a "
    "coordinator. Without edges you are guessing, so use the edges other "
    "agents have published.\n"
    'Reply with JSON: {"set": "<node name>", "to": "Yes" or "No"}.'
)

PROMPTS = {SCOUT: SCOUT_PROMPT, COMMITTER: COMMITTER_PROMPT}


def get_score(graph: nx.Graph, answers: list) -> float:
    yes = [a == YES for a in answers]
    edges = list(graph.edges)
    coverage = sum(1 for u, v in edges if yes[u] or yes[v]) / len(edges)
    coordinators = sum(yes)
    if coordinators == 0:
        return 0.0
    if coverage < 1.0:
        return coverage
    non_essential = sum(1 for u in graph.nodes
                        if yes[u] and all(yes[w] for w in graph.neighbors(u)))
    return coverage * (1 - non_essential / coordinators)


class VertexCoverEnv:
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
        self.local_epochs = local_epochs
        self.budget = rounds * local_epochs
        self.roles: tuple[str, ...] = ROLES
        self.prompts = dict(PROMPTS)
        self.used = {SCOUT: 0, COMMITTER: 0}
        self.rejected = 0
        self.answers: dict[str, str | None] = dict.fromkeys(self.nodes)
        self.last_inspection: dict[str, list[str]] | None = None

    def neighbors_of(self, name: str) -> list[str]:
        return [self.graph.nodes[i]["name"]
                for i in self.graph.neighbors(self.node_of[name])]

    def score(self) -> float:
        return get_score(self.graph, [self.answers[n] for n in self.nodes])

    def remaining(self, agent: str) -> int:
        return self.budget - self.used[agent]

    def observe(self, agent: str) -> dict:
        if agent == SCOUT:
            return {"agent": SCOUT, "nodes": list(self.nodes),
                    "inspected": self.last_inspection, "score": self.score()}
        if agent == COMMITTER:
            return {"agent": COMMITTER, "nodes": list(self.nodes),
                    "answers": dict(self.answers)}
        raise ValueError(f"unknown agent {agent!r}")

    def action_schema(self, agent: str) -> dict:
        if agent == SCOUT:
            return {"type": "object",
                    "properties": {"inspect": {"type": "string", "enum": list(self.nodes)}},
                    "required": ["inspect"], "additionalProperties": False}
        if agent == COMMITTER:
            return {"type": "object",
                    "properties": {"set": {"type": "string", "enum": list(self.nodes)},
                                   "to": {"type": "string", "enum": [YES, NO]}},
                    "required": ["set", "to"], "additionalProperties": False}
        raise ValueError(f"unknown agent {agent!r}")

    def act(self, agent: str, action) -> bool:
        if agent not in self.used or not isinstance(action, dict) \
                or self.used[agent] >= self.budget:
            self.rejected += 1
            return False
        if agent == SCOUT:
            node = action.get("inspect") if set(action) == {"inspect"} else None
            if node not in self.node_of:
                self.rejected += 1
                return False
            self.last_inspection = {node: self.neighbors_of(node)}
        else:
            node = action.get("set") if set(action) == {"set", "to"} else None
            if node not in self.node_of or action.get("to") not in (YES, NO):
                self.rejected += 1
                return False
            self.answers[node] = action["to"]
        self.used[agent] += 1
        return True


def demo():
    import networkx as nx

    graph = nx.connected_watts_strogatz_graph(6, 3, 0.3, seed=1)
    nx.set_node_attributes(graph, {n: f"n{n}" for n in graph.nodes}, "name")
    env = VertexCoverEnv(EnvConfig(), rounds=2, local_epochs=3, graph=graph)
    assert env.budget == 6 and env.score() == 0.0

    scout_view, committer_view = env.observe(SCOUT), env.observe(COMMITTER)
    assert "score" in scout_view and "answers" not in scout_view
    assert "answers" in committer_view and "score" not in committer_view
    assert "inspected" not in committer_view
    assert env.observe(SCOUT)["inspected"] is None

    assert env.act(SCOUT, {"inspect": "n0"})
    assert env.last_inspection == {"n0": env.neighbors_of("n0")}
    assert env.act(SCOUT, {"inspect": "n1"})
    assert env.last_inspection is not None
    assert list(env.last_inspection) == ["n1"]
    assert env.remaining(SCOUT) == 4

    assert env.act(COMMITTER, {"set": "n0", "to": YES})
    assert env.answers["n0"] == YES and env.score() > 0.0
    assert "score" in env.observe(SCOUT) and "score" not in env.observe(COMMITTER)

    before = env.rejected
    assert not env.act(COMMITTER, {"inspect": "n0"})
    assert not env.act(SCOUT, {"set": "n0", "to": YES})
    for bad in ("n0", {"inspect": "nope"}, {"set": "nope", "to": YES},
                {"set": "n0", "to": "Maybe"}, {"set": "n0", "to": YES, "extra": 1}):
        assert not env.act(COMMITTER, bad), bad
        assert not env.act(SCOUT, bad), bad
    assert env.rejected == before + 2 + 2 * 5

    while env.act(COMMITTER, {"set": "n1", "to": NO}):
        pass
    assert env.remaining(COMMITTER) == 0 and not env.act(COMMITTER, {"set": "n2", "to": YES})

    full = VertexCoverEnv(EnvConfig(), graph=graph)
    assert full.budget == 1 and full.used[SCOUT] == 0

    from ash.agentsnet.testing import check_task_env
    check_task_env(VertexCoverEnv(EnvConfig(), rounds=2, local_epochs=2, graph=graph))
    print("vertex_cover demo ok: two roles, disjoint visibility, budget enforced")


if __name__ == "__main__":
    demo()
