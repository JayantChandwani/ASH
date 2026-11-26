from __future__ import annotations

from ash.envs.agentsnet.env import COMMITTER, SCOUT, SOLO
from ash.kg import Triple


def read_observation(observation: dict) -> list[Triple]:
    agent = observation["agent"]
    edges = [Triple(node, "CONNECTED_TO", neighbour)
             for node, neighbours in (observation.get("inspected") or {}).items()
             for neighbour in neighbours]
    states = [Triple(node, "HAS_STATE", value)
              for node, value in observation.get("answers", {}).items()
              if value is not None]
    if agent == SCOUT:
        return edges
    if agent == SOLO:
        return edges + states
    return states


def write_observation(observation: dict) -> str:
    agent = observation["agent"]
    lines = []
    if agent in (SCOUT, SOLO):
        lines += [f"The {agent} inspected {node}, whose neighbours are "
                  f"{', '.join(neighbours)}."
                  for node, neighbours in (observation.get("inspected") or {}).items()]
    if agent != SCOUT:
        lines += [f"The {agent} answered {node}: {value}."
                  for node, value in observation.get("answers", {}).items()
                  if value is not None]
    return " ".join(lines)


def demo():
    import networkx as nx

    from ash.envs.agentsnet.env import EnvConfig
    from ash.envs.agentsnet.tasks.vertex_cover import YES, VertexCoverEnv
    from ash.extractor import Extractor

    graph = nx.connected_watts_strogatz_graph(6, 3, 0.3, seed=1)
    nx.set_node_attributes(graph, {n: f"n{n}" for n in graph.nodes}, "name")
    env = VertexCoverEnv(EnvConfig(), rounds=2, local_epochs=2, graph=graph)
    ex = Extractor(read_observation)

    empty = ex.observe(SCOUT, 0, env.observe(SCOUT))
    assert empty.added == [] and empty.removed == [], "nothing inspected yet"

    env.act(SCOUT, {"inspect": "n0"})
    first = ex.observe(SCOUT, 0, env.observe(SCOUT), action={"inspect": "n0"})
    assert {t.key() for t in first.added} == {("n0", "CONNECTED_TO", n) for n in env.neighbors_of("n0")}

    env.act(SCOUT, {"inspect": "n1"})
    second = ex.observe(SCOUT, 1, env.observe(SCOUT), action={"inspect": "n1"})
    assert {t.key() for t in second.added} == {("n1", "CONNECTED_TO", n) for n in env.neighbors_of("n1")}
    assert second.removed == [], "CONNECTED_TO is many-valued, a new edge never replaces an old one"

    env.act(COMMITTER, {"set": "n0", "to": YES})
    answer = ex.observe(COMMITTER, 0, env.observe(COMMITTER), action={"set": "n0", "to": YES})
    assert {t.key() for t in answer.added} == {("n0", "HAS_STATE", "Yes")}

    prose = write_observation(env.observe(SCOUT))
    assert prose.startswith("The scout inspected "), prose
    assert ", whose neighbours are " in prose, prose
    assert "score" not in prose, "the score never leaves the client"
    assert write_observation(env.observe(COMMITTER)) == "The committer answered n0: Yes."
    assert write_observation({"agent": SCOUT, "inspected": None}) == "", \
        "an empty observation produces no document"

    env.act(COMMITTER, {"set": "n0", "to": "No"})
    revised = ex.observe(COMMITTER, 1, env.observe(COMMITTER), action={"set": "n0", "to": "No"})
    assert {t.key() for t in revised.added} == {("n0", "HAS_STATE", "No")}
    assert {t.key() for t in revised.removed} == {("n0", "HAS_STATE", "Yes")}, \
        "HAS_STATE is single-valued, the new answer replaces the old one"

    assert ex.dropped == 0, "every relation the extractor uses is in the set"
    print("agentsnet extractor demo ok: edges from the scout, answers from the committer")


if __name__ == "__main__":
    demo()
