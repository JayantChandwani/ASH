"""PPR retrieval over the shared graph structure.

Graph population is explicit: ``add_triples`` folds facts into ``self.graph``
(undirected edges, weight = co-occurrence count); ``refresh_synonyms``
rebuilds ``self.syns`` (graded same-as links from the injected
``synonym_fn``). ``retrieve`` syncs both from the store first, so callers
never refresh by hand.

Seeds are personalization mass on the entities matching the query terms;
the walk spreads it, and facts score by endpoint mass — multi-hop facts
with no query tokens of their own still surface, decayed by distance.

Deferred (v1 had it; returns as a separate swap): model-based completion
readout.
"""
from __future__ import annotations

from collections.abc import Callable, Collection

import numpy as np

from ash.kg import KGStore, Triple, as_triple
from ash.logger import get_logger
from ash.retrieval import Retriever, tokens

log = get_logger(__name__)


class PPRRetriever(Retriever):
    """Seed-match entities, spread mass, rank facts by endpoint mass."""

    def __init__(self, store: KGStore, damping: float = 0.85, iters: int = 20,
                 synonym_fn: Callable[[list[str]], dict] | None = None):
        self.store = store
        self.damping = damping
        self.iters = iters
        # (entities) -> {a: {b: weight}} graded same-as links; None = fact edges only.
        self.synonym_fn = synonym_fn
        self.graph: dict[str, dict[str, float]] = {}
        self.syns: dict[str, dict[str, float]] = {}
        self._synced_triples = 0
        self._synced_entities = 0

    def add_triples(self, triples: Collection[Triple | tuple]) -> None:
        """Fold triples into the graph (undirected, weight = co-occurrence)."""
        for raw in triples:
            t = as_triple(raw)
            for a, b in ((t.subject, t.object), (t.object, t.subject)):
                self.graph.setdefault(a, {})
                self.graph[a][b] = self.graph[a].get(b, 0.0) + 1.0

    def refresh_synonyms(self) -> None:
        """Rebuild graded same-as links from the current entities."""
        self.syns = dict(self.synonym_fn(self.store.entities) or {}) \
            if self.synonym_fn is not None else {}

    def _sync(self) -> None:
        """Fold in store triples added since the last call (stores are
        append-only, so the triple count detects change)."""
        triples = self.store.triples
        if len(triples) != self._synced_triples:
            self.add_triples(triples[self._synced_triples:])
            self._synced_triples = len(triples)
        if (self.synonym_fn is not None
                and len(self.store.entities) != self._synced_entities):
            self.refresh_synonyms()
            self._synced_entities = len(self.store.entities)

    def _merged(self) -> dict[str, dict[str, float]]:
        """Fact edges + synonym edges (synonym weight wins on collision)."""
        if not self.syns:
            return self.graph
        merged = {n: dict(nbrs) for n, nbrs in self.graph.items()}
        for a, nbrs in self.syns.items():
            for b, w in nbrs.items():
                merged.setdefault(a, {})[b] = w
        return merged

    def _seeds(self, wanted: set[str]) -> dict[str, float]:
        """Entities sharing query tokens, weighted by overlap fraction."""
        seeds: dict[str, float] = {}
        for e in self.store.entities:
            hit = tokens(e) & wanted
            if hit:
                seeds[e] = len(hit) / len(wanted)
        return seeds

    def _ppr(self, graph: dict[str, dict[str, float]],
             seeds: dict[str, float]) -> dict[str, float]:
        """Personalized PageRank by power iteration (dangling -> personalization)."""
        nodes = sorted(set(graph) | set(seeds))
        idx = {n: i for i, n in enumerate(nodes)}
        e = np.zeros(len(nodes))
        for s, w in seeds.items():
            if s in idx:
                e[idx[s]] += w
        if e.sum() == 0:
            return {}
        e /= e.sum()
        transition = np.zeros((len(nodes),) * 2)
        for s, nbrs in graph.items():
            total = sum(nbrs.values())
            if total <= 0:
                continue
            for t, w in nbrs.items():
                transition[idx[t], idx[s]] += w / total
        dangling = transition.sum(axis=0) < 1e-12
        p = e.copy()
        for _ in range(self.iters):
            p = ((1 - self.damping) * e
                 + self.damping * (transition @ p + p[dangling].sum() * e))
        return {nodes[i]: float(p[i]) for i in range(len(nodes))}

    def retrieve(self, terms: Collection[str], k: int = 8) -> list[Triple]:
        self._sync()
        wanted = tokens(" ".join(terms))
        if not wanted or k <= 0:
            return []
        scores = self._ppr(self._merged(), self._seeds(wanted))
        if not scores:
            return []
        top = max(scores.values()) or 1.0
        scored = [Triple(t.subject, t.predicate, t.object,
                         min((scores.get(t.subject, 0.0)
                              + scores.get(t.object, 0.0)) / 2 / top, 1.0))
                  for t in self.store.triples
                  if scores.get(t.subject, 0.0) + scores.get(t.object, 0.0) > 0]
        scored.sort(key=lambda t: t.confidence, reverse=True)
        log.debug("retrieve %r -> %d facts", sorted(wanted), len(scored))
        return scored[:k]
