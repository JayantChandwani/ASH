from __future__ import annotations

import networkx as nx

from ash.agentsnet.env import COMMITTER, SCOUT, GraphTaskEnv

NONE = "None"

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
    "You are the Committer. You pair agents up: every node should be in at most "
    "one pair, and two nodes in a pair must name each other.\n"
    "You act on one node at a time. Name a node it is paired with, or \"None\" "
    "if every one of its neighbours is already paired with someone else. You "
    "can see every answer so far. You cannot see any edge, and you are never "
    "told the score.\n"
    "Naming a node that is not a neighbour loses points. Naming a neighbour "
    "that does not name you back loses points. Saying \"None\" while a "
    "neighbour also says \"None\" loses points, so leave no two connected "
    "nodes both unpaired. Without edges you are guessing, so use the edges "
    "other agents have published.\n"
    'Reply with JSON: {"set": "<node name>", "to": "<name>" or "None"}.'
)

PROMPTS = {SCOUT: SCOUT_PROMPT, COMMITTER: COMMITTER_PROMPT}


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

    from ash.agentsnet.env import EnvConfig
    from ash.agentsnet.testing import check_task_env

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
