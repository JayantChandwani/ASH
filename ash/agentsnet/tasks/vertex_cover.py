from __future__ import annotations

import itertools

import networkx as nx

from ash.agentsnet.env import COMMITTER, SCOUT, SOLO, EnvConfig, GraphTaskEnv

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

SOLO_PROMPT = (
    "You work alone. You decide whether each node is a coordinator: \"Yes\" or "
    "\"No\". You can inspect a node, which reveals its neighbours, and you can "
    "set any node's answer. You see every answer so far and the current score.\n"
    "The rule: every edge must have at least one coordinator endpoint, and "
    "every coordinator must have at least one neighbour that is not a "
    "coordinator. Remember the edges you have found instead of inspecting the "
    "same node again.\n"
    'Reply with JSON: either {"inspect": "<node name>"} or '
    '{"set": "<node name>", "to": "Yes" or "No"}.'
)

PROMPTS = {SCOUT: SCOUT_PROMPT, COMMITTER: COMMITTER_PROMPT, SOLO: SOLO_PROMPT}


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


def cover_breakdown(graph: nx.Graph, answers: list) -> dict:
    yes = [a == YES for a in answers]
    edges = list(graph.edges)
    return {"coverage": sum(1 for u, v in edges if yes[u] or yes[v]) / len(edges) if edges else 0.0,
            "coordinators": sum(yes),
            "non_essential": sum(1 for u in graph.nodes
                                 if yes[u] and all(yes[w] for w in graph.neighbors(u))),
            "answered": sum(a is not None for a in answers)}


def min_vertex_cover(graph: nx.Graph) -> int | None:
    n = graph.number_of_nodes()
    if n > 20:
        return None
    edges = list(graph.edges)
    for size in range(n + 1):
        for subset in itertools.combinations(range(n), size):
            cover = set(subset)
            if all(u in cover or v in cover for u, v in edges):
                return size
    return None


class VertexCoverEnv(GraphTaskEnv):

    def prompts_for(self) -> dict[str, str]:
        return PROMPTS

    def values(self) -> list[str]:
        return [YES, NO]

    def score(self) -> float:
        return get_score(self.graph, [self.answers[n] for n in self.nodes])

    def breakdown(self) -> dict:
        return {**cover_breakdown(self.graph, [self.answers[n] for n in self.nodes]),
                "min_cover": min_vertex_cover(self.graph)}


def demo():
    import networkx as nx

    graph = nx.connected_watts_strogatz_graph(6, 3, 0.3, seed=1)
    nx.set_node_attributes(graph, {n: f"n{n}" for n in graph.nodes}, "name")
    env = VertexCoverEnv(EnvConfig(), rounds=2, local_epochs=3, graph=graph)
    assert env.budget == 6 and env.score() == 0.0
    solo = VertexCoverEnv(EnvConfig(split=False), rounds=2, local_epochs=3, graph=graph)
    assert solo.prompts == {SOLO: SOLO_PROMPT} and "cannot" not in SOLO_PROMPT, \
        "solo gets one consistent prompt, not the role prompts pasted together"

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
