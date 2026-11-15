from __future__ import annotations

import itertools

import networkx as nx

from ash.agentsnet.env import COMMITTER, SCOUT, SOLO, EnvConfig, GraphTaskEnv
from ash.prompts import load

YES, NO = "Yes", "No"

SCOUT_PROMPT = load("agentsnet", SCOUT)
COMMITTER_PROMPT = load("agentsnet", "vertex_cover", COMMITTER)
SOLO_PROMPT = load("agentsnet", "vertex_cover", SOLO)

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

    probed = VertexCoverEnv(EnvConfig(), rounds=2, local_epochs=3, graph=graph)
    probed.prepare_probes(seed=7, count=8)
    questions = [q for q in (probed.probe(i) for i in range(8)) if q is not None]
    assert len(questions) == 8, "a graph with edges has questions"
    assert {q.answer for q in questions} == {"yes", "no"}, \
        "half the pairs are edges and half are not"
    assert all(q.options == ("yes", "no", "unknown") for q in questions)
    wide = VertexCoverEnv(EnvConfig(), rounds=2, local_epochs=3, graph=graph)
    wide.prepare_probes(seed=7, count=64)
    pool = [q for q in (wide.probe(i) for i in range(wide.probe_count)) if q is not None]
    assert sum(q.answer == "yes" for q in pool) == sum(q.answer == "no" for q in pool), \
        "as many edges as non-edges, even when the graph has fewer than count/2 of either"
    assert not any(q.seen for q in questions), "nothing inspected yet"
    zero, cycle = probed.probe(0), probed.probe(8)
    assert zero is not None and cycle is not None and zero.text == cycle.text, \
        "questions cycle"
    first = zero.text.split()
    assert probed.act(SCOUT, {"inspect": first[1]}), first
    assert probed.inspected == {first[1]}
    again, other = probed.probe(0), probed.probe(1)
    assert again is not None and again.seen, "inspecting either endpoint makes a pair seen"
    assert other is not None and not other.seen, "an untouched pair stays unseen"

    from ash.agentsnet.testing import check_task_env
    check_task_env(VertexCoverEnv(EnvConfig(), rounds=2, local_epochs=2, graph=graph))
    print("vertex_cover demo ok: two roles, disjoint visibility, budget enforced")


if __name__ == "__main__":
    demo()
