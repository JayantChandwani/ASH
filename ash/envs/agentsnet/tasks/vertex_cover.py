from __future__ import annotations

import itertools

import networkx as nx

from ash.envs.agentsnet.env import COMMITTER, SCOUT, SOLO, EnvConfig, GraphTaskEnv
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
    probed.prepare_probes(seed=7)
    fresh = [probed.probe(i, SCOUT) for i in range(6)]
    assert all(q is not None and not q.seen for q in fresh), \
        "with nothing inspected, every question falls through to an unseen pair"
    assert all(q is not None and q.options == ("yes", "no", "unknown") for q in fresh)
    assert probed.act(SCOUT, {"inspect": "n0"})
    yes, no, unseen = (probed.probe(i, SCOUT) for i in range(3))
    assert yes is not None and yes.seen and yes.answer == "yes" and "n0" in yes.terms, \
        "slot one asks about a seen pair that are neighbours"
    assert no is not None and no.seen and no.answer == "no" and "n0" in no.terms, \
        "slot two asks about a seen pair that are not"
    assert unseen is not None and not unseen.seen, "slot three asks about an unseen pair"
    assert probed.probe(4, SCOUT) == probed.probe(4, SCOUT), "the same index asks the same question"
    committer = probed.probe(0, COMMITTER)
    assert committer is not None and not committer.seen, \
        "the committer has not seen the inspection until the round's facts are shared"
    probed.mark_shared()
    shared = probed.probe(0, COMMITTER)
    assert shared is not None and shared.seen and shared.answer == "yes", \
        "after sharing, the committer is asked about it"

    from ash.envs.agentsnet.testing import check_task_env
    check_task_env(VertexCoverEnv(EnvConfig(), rounds=2, local_epochs=2, graph=graph))
    env.prepare_probes(seed=0)
    asked = next(q for q in (env.probe(i) for i in range(env.probe_count))
                 if q is not None and q.answer == "yes")
    left, right = asked.terms
    assert env.evidence(asked, f"({left}, CONNECTED_TO, Ann)\n(Bob, CONNECTED_TO, {right})") \
        is False, "the two names must be on one line"
    refused = next(q for q in (env.probe(i) for i in range(env.probe_count))
                   if q is not None and q.answer == "no")
    assert env.evidence(refused, "anything") is None, \
        "no single fact says two nodes are not neighbours"
    assert env.evidence(asked, f"({left}, CONNECTED_TO, {right})")
    assert env.evidence(asked, f"({right}, CONNECTED_TO, {left})"), "either way round"
    assert not env.evidence(asked, f"({left}, HAS_STATE, Yes)"), "the relation has to be named"
    assert not env.evidence(asked, "nothing here")
    assert not env.evidence(asked, f"({left}, CONNECTED_TO, Nobody)"), "both names are needed"

    print("vertex_cover demo ok: two roles, disjoint visibility, budget enforced")


if __name__ == "__main__":
    demo()
