"""The shared Knowledge Graph: ASH's semantic memory substrate.

A real graph, not a fact list:

- **Nodes** are the entity concepts appearing as subject/object of triples
  (one node per concept string, embedded once for seed matching).
- **Edges** are the predicate relations connecting them; each edge references
  the fact key ``(s, p, o)`` and carries its per-client confidence list.
- **Retrieval** is graph-aware (GraphRAG-style): nodes are matched against the
  query (lexical + embedding), the top seed nodes are expanded outward
  collecting all incident facts up to ``max_hops`` — a fact can be retrieved
  because it is *connected to* a matched concept even when its own text never
  matches the query, which flat text retrieval structurally cannot do.
- Candidates are scored by lexical match + embedding similarity + a
  connectivity bonus for matched endpoints (seed endpoints weigh more than
  hop-2 neighbors, later hops are mildly discounted); confidence breaks ties.
  Failures (embedding endpoint down) raise loudly — research surface.
"""

from __future__ import annotations

import re

import numpy as np

from ash.triple import kind_of, merge


def _stem(word: str) -> str:
    """Cheap suffix normalization: targets -> target, obstacles -> obstacle."""
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us")):
        return word[:-1]
    return word


def _tokens(s: str) -> set[str]:
    return {_stem(w) for w in re.split(r"[^a-z0-9]+", s.lower()) if w}


def _match_score(key, query_tokens: set[str]) -> float:
    """Lexical match between a fact key and the query tokens.

    Exact stem hits score 1.0; a prefix pair (>= 4 chars, when one is a true
    prefix of the other, e.g. charge/charging) scores 0.5.
    """
    key_tokens = set()
    for part in key:
        key_tokens |= _tokens(part)
    score = float(len(key_tokens & query_tokens))
    for kt in key_tokens - query_tokens:
        if any(len(qt) >= 4 and (qt.startswith(kt) or kt.startswith(qt))
               for qt in query_tokens - key_tokens):
            score += 0.5
    return score


class KnowledgeGraph:
    """Semantic graph of facts with hybrid, graph-aware retrieval.

    ``embedder`` (optional) enables embedding-based node/fact matching;
    without it retrieval is lexical-only (explicit caller choice, not a
    hidden fallback).
    """

    def __init__(self, embedder=None, n_seeds: int = 5, max_hops: int = 2):
        self.facts: dict[tuple[str, str, str], list[float]] = {}
        self.embedder = embedder
        self.n_seeds = n_seeds  # top matched nodes that seed the expansion
        self.max_hops = max_hops
        self._adj: dict[str, dict[str, set]] = {}   # node -> {neighbor: fact keys}
        self._fact_vecs: dict = {}                  # fact key -> embedding
        self._node_vecs: dict = {}                  # node -> embedding

    def add(self, key: tuple[str, str, str], confidence: float) -> None:
        """Add one fact occurrence: graph edge + confidence (dedup by key)."""
        if key not in self.facts:
            self._add_to_graph(key)
        self.facts.setdefault(key, []).append(confidence)

    def _add_to_graph(self, key: tuple[str, str, str]) -> None:
        s, _p, o = key
        if self.embedder is not None:
            if key not in self._fact_vecs:
                vec = self.embedder.embed(f"{s} {_p} {o}")
                self._fact_vecs[key] = vec
            for node in (s, o):
                if node not in self._node_vecs:
                    self._node_vecs[node] = self.embedder.embed(node)
        self._adj.setdefault(s, {}).setdefault(o, set()).add(key)
        self._adj.setdefault(o, {}).setdefault(s, set()).add(key)

    def _node_score(self, node: str, query_tokens: set[str], qvec) -> float:
        score = float(len(_tokens(node) & query_tokens))
        if qvec is not None and node in self._node_vecs:
            score += max(float(np.dot(qvec, self._node_vecs[node])), 0.0)
        return score

    def _expand(self, query_tokens: set[str], qvec, kinds: tuple | None):
        """Seed-node matching + hop expansion over the graph.

        Returns ``(candidates, fact_hops, node_scores, seeds)``: candidates are
        fact keys reachable within ``self.max_hops`` of the top ``self.n_seeds``
        seed nodes, with their minimal hop distance (1 = incident to a seed
        node, 2 = reachable only through a seed's neighbor). Kind filter drops
        other-kind facts before ranking.
        """
        node_scores = {n: self._node_score(n, query_tokens, qvec) for n in self._adj}
        seeds = {n for n in sorted(node_scores, key=lambda n: -node_scores[n])[:self.n_seeds]}
        fact_hops: dict[tuple, int] = {}
        visited: set[str] = set()
        frontier = seeds
        for hop in range(1, self.max_hops + 1):
            next_frontier: set[str] = set()
            for node in frontier - visited:
                visited.add(node)
                for neighbor, keys in self._adj.get(node, {}).items():
                    for k in keys:
                        fact_hops[k] = min(fact_hops.get(k, hop), hop)
                    if neighbor not in visited:
                        next_frontier.add(neighbor)
            frontier = next_frontier
        if kinds:
            fact_hops = {k: h for k, h in fact_hops.items() if kind_of(k[1]) in kinds}
        return list(fact_hops), fact_hops, node_scores, seeds

    def _fact_score(self, key, hops: int, query_tokens: set[str], qvec,
                    node_scores: dict, seeds: set) -> float:
        """Hybrid fact score: lexical + embedding + graph-connectivity bonus
        + utility (support).

        Matching an endpoint node directly (a seed) contributes more than
        reaching the fact through a hop-2 neighbor; later hops are mildly
        discounted — locality matters. **Support** (how many clients/rounds
        independently reported the fact) is the utility signal: corroborated
        facts outrank one-off inventions.
        """
        score = _match_score(key, query_tokens)
        if qvec is not None and key in self._fact_vecs:
            score += max(float(np.dot(qvec, self._fact_vecs[key])), 0.0)
        for endpoint in (key[0], key[2]):
            if endpoint in node_scores:
                weight = 1.0 if endpoint in seeds else 0.5
                score += weight * node_scores[endpoint]
        # utility: support bonus caps at 3 independent reports
        score += 0.25 * min(len(self.facts.get(key, [])) - 1, 2)
        return score * (1.0 if hops <= 1 else 0.8)

    def rank(self, state, kinds: tuple | None = None, use_confidence: bool = True,
             top_k: int = 3) -> list[tuple[str, str, str]]:
        """Rank facts for ``state`` via graph-expanded hybrid retrieval.

        With ``use_confidence=False`` (the no-confidence ablation) confidence is
        excluded from tie-breaking as well as from the caller's rendering.
        """
        query_tokens = _tokens(str(state))
        qvec = self.embedder.embed(str(state)) if self.embedder is not None else None
        candidates, fact_hops, node_scores, seeds = self._expand(
            query_tokens, qvec, kinds)
        if not seeds:  # nothing matched: all facts are candidates, no graph bonus
            candidates, fact_hops, seeds = list(self.facts), {}, set()
        ranked = sorted(candidates, key=lambda k: (
            -self._fact_score(k, fact_hops.get(k, 1), query_tokens, qvec, node_scores, seeds),
            -merge(self.facts[k]) if use_confidence else 0.0))
        return ranked[:top_k]
