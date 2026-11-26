from __future__ import annotations

import networkx as nx

from ash.envs.agentsnet.env import COMMITTER, SCOUT, SOLO, GraphTaskEnv
from ash.prompts import load

NONE = "None"

SCOUT_PROMPT = load("agentsnet", SCOUT)
COMMITTER_PROMPT = load("agentsnet", "matching", COMMITTER)
SOLO_PROMPT = load("agentsnet", "matching", SOLO)

PROMPTS = {SCOUT: SCOUT_PROMPT, COMMITTER: COMMITTER_PROMPT, SOLO: SOLO_PROMPT}


def get_score(graph: nx.Graph, answers: list) -> float:
    order = graph.number_of_nodes()
    if not order:
        return 0.0
    names = {n: graph.nodes[n]["name"] for n in graph.nodes}
    partner = {names[n]: answers[n] for n in graph.nodes}
    inconsistent = 0
    for n in graph.nodes:
        chosen = answers[n]
        if chosen is None:
            inconsistent += 1
        elif chosen != NONE:
            if (chosen not in [names[u] for u in graph.neighbors(n)]
                    or partner[chosen] != names[n]):
                inconsistent += 1
        else:
            for v in graph.neighbors(n):
                if answers[v] == NONE:
                    inconsistent += 1
                    break
    return (order - inconsistent) / order


def pairing_breakdown(graph: nx.Graph, answers: list) -> dict:
    names = {n: graph.nodes[n]["name"] for n in graph.nodes}
    index = {v: k for k, v in names.items()}
    near = {names[n]: {names[u] for u in graph.neighbors(n)} for n in graph.nodes}
    pairs: set[frozenset[str]] = set()
    for n in graph.nodes:
        chosen = answers[n]
        if chosen is None or chosen == NONE or chosen not in near[names[n]]:
            continue
        if answers[index[chosen]] == names[n]:
            pairs.add(frozenset((names[n], chosen)))
    return {"pairs": len(pairs), "paired": 2 * len(pairs),
            "abstained": sum(a == NONE for a in answers),
            "unanswered": sum(a is None for a in answers),
            "max_matching": len(nx.max_weight_matching(graph, maxcardinality=True))}


class MatchingEnv(GraphTaskEnv):

    def prompts_for(self) -> dict[str, str]:
        return PROMPTS

    def values(self) -> list[str]:
        return [*self.nodes, NONE]

    def score(self) -> float:
        return get_score(self.graph, [self.answers[n] for n in self.nodes])

    def breakdown(self) -> dict:
        return pairing_breakdown(self.graph, [self.answers[n] for n in self.nodes])


def demo():
    import networkx as nx

    from ash.envs.agentsnet.env import EnvConfig
    from ash.envs.agentsnet.testing import check_task_env

    graph = nx.path_graph(4)
    nx.set_node_attributes(graph, dict(zip(graph.nodes, "ABCD", strict=True)), "name")

    env = MatchingEnv(EnvConfig(task="matching"), rounds=2, local_epochs=2, graph=graph)
    check_task_env(env)
    assert env.values() == ["A", "B", "C", "D", "None"], env.values()
    assert env.score() == 0.0, "no answer counts against you"

    assert env.act(SCOUT, {"inspect": "A"})
    assert env.last_inspection == {"A": ["B"]}

    assert env.act(COMMITTER, {"set": "A", "to": "B"})
    assert env.score() == 0.0, "B has not named A back, and C and D are unanswered"
    assert env.act(COMMITTER, {"set": "B", "to": "A"})
    assert env.score() == 0.5, "A and B are paired, C and D are not yet answered"
    assert env.act(COMMITTER, {"set": "C", "to": "D"})
    assert env.score() == 0.5, "D has not named C back"
    assert env.act(COMMITTER, {"set": "D", "to": "C"})
    assert env.score() == 1.0, "two mutual pairs"
    assert env.breakdown() == {"pairs": 2, "paired": 4, "abstained": 0, "unanswered": 0,
                               "max_matching": 2}, env.breakdown()

    before = env.rejected
    assert not env.act(COMMITTER, {"set": "A", "to": "Zed"})
    assert not env.act(COMMITTER, {"set": "Zed", "to": "A"})
    assert not env.act(SCOUT, {"set": "A", "to": "B"})
    assert env.rejected == before + 3

    assert get_score(graph, ["B", "A", "D", "C"]) == 1.0
    assert get_score(graph, ["B", "A", NONE, NONE]) == 0.5, "C and D touch and both abstained"
    assert get_score(graph, ["B", NONE, "D", "C"]) == 0.75, "a one-sided claim costs the claimant"
    assert get_score(graph, [NONE] * 4) == 0.0, "every neighbour also abstained"
    assert get_score(graph, [None] * 4) == 0.0, "no answer counts against you"
    assert get_score(graph, ["C", "A", "D", "C"]) == 0.5, "A named a node it is not joined to"
    assert pairing_breakdown(graph, ["C", "A", "D", "C"])["pairs"] == 1
    assert pairing_breakdown(graph, [None] * 4)["max_matching"] == 2

    print("matching demo ok: mutual pairs score, one-sided and non-neighbour claims lose, "
          "adjacent abstentions lose")


if __name__ == "__main__":
    demo()
