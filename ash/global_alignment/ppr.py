from __future__ import annotations

from collections.abc import Collection

import numpy as np

from ash.kg import KGStore, Triple
from ash.logger import get_logger
from ash.retrieval import Retriever, newest, tokens

log = get_logger(__name__)

Graph = dict[str, dict[str, float]]


def pagerank(graph: Graph, seeds: dict[str, float], damping: float = 0.85,
             iters: int = 20) -> dict[str, float]:
    nodes = sorted(set(graph) | set(seeds))
    index = {n: i for i, n in enumerate(nodes)}
    restart = np.zeros(len(nodes))
    for node, weight in seeds.items():
        restart[index[node]] += weight
    if restart.sum() == 0:
        return {}
    restart /= restart.sum()
    transition = np.zeros((len(nodes), len(nodes)))
    for source, neighbours in graph.items():
        total = sum(neighbours.values())
        for target, weight in neighbours.items():
            transition[index[target], index[source]] += weight / total
    dangling = transition.sum(axis=0) < 1e-12
    p = restart.copy()
    for _ in range(iters):
        p = ((1 - damping) * restart
             + damping * (transition @ p + p[dangling].sum() * restart))
    return {nodes[i]: float(p[i]) for i in range(len(nodes))}


class PPRRetriever(Retriever[Triple]):

    def __init__(self, store: KGStore, damping: float = 0.85, iters: int = 20):
        self.store = store
        self.damping = damping
        self.iters = iters

    def retrieve(self, terms: Collection[str], k: int = 8) -> list[Triple]:
        wanted = tokens(" ".join(terms))
        if k <= 0:
            return []
        rank = self._pagerank(self._graph(), self._seeds(wanted)) if wanted else {}
        if not rank:
            return newest(self.store.triples, k)
        top = max(rank.values()) or 1.0
        scored = []
        for fact in self.store.triples:
            weight = rank.get(fact.subject, 0.0) + rank.get(fact.object, 0.0)
            if weight > 0:
                scored.append((weight / 2 / top, fact))
        if not scored:
            return newest(self.store.triples, k)
        scored.sort(key=lambda pair: pair[0], reverse=True)
        log.debug("retrieve %r -> %d facts", sorted(wanted), len(scored))
        return [fact for _, fact in scored[:k]]

    def _graph(self) -> Graph:
        graph: Graph = {}
        for fact in self.store.triples:
            for a, b in ((fact.subject, fact.object), (fact.object, fact.subject)):
                graph.setdefault(a, {})
                graph[a][b] = graph[a].get(b, 0.0) + 1.0
        return graph

    def _seeds(self, wanted: set[str]) -> dict[str, float]:
        seeds: dict[str, float] = {}
        for entity in self.store.entities:
            hit = tokens(entity) & wanted
            if hit:
                seeds[entity] = len(hit) / len(wanted)
        return seeds

    def _pagerank(self, graph: Graph, seeds: dict[str, float]) -> dict[str, float]:
        return pagerank(graph, seeds, self.damping, self.iters)


def demo():
    store = KGStore([Triple("n0", "CONNECTED_TO", "n1"), Triple("n1", "CONNECTED_TO", "n2"),
                     Triple("n5", "CONNECTED_TO", "n6")])
    ppr = PPRRetriever(store)
    found = ppr.retrieve(["n0"], k=2)
    assert found[0] == Triple("n0", "CONNECTED_TO", "n1"), found
    assert Triple("n1", "CONNECTED_TO", "n2") in found, "one hop further is reached through n1"
    assert Triple("n5", "CONNECTED_TO", "n6") not in ppr.retrieve(["n0"], k=10), \
        "a disconnected fact gets no weight"
    assert ppr.retrieve([], k=1) == newest(ppr.store.triples, 1) != [], \
        "when nothing matches, the newest facts come back"
    assert ppr.retrieve(["n0"], k=0) == []
    print("ppr demo ok: seeds from query words, multi-hop through the graph, disconnected facts out")


if __name__ == "__main__":
    demo()
