"""Server implementations for the ablation ladder.

All KG servers delegate the graph (facts, adjacency, embeddings, hop
retrieval) to :class:`ash.core.knowledge_graph.KnowledgeGraph` and differ only
in what they *render*: SimServer (kg + confidence) returns triples with
confidence; NoConfidenceServer (kg) returns bare ``(s p o)`` strings; and the
text arm (B2) keeps a flat free-text memory with lexical retrieval — the
control that isolates the value of graph structure.
"""

from __future__ import annotations



from ash.core.knowledge_graph import KnowledgeGraph, _match_score, _tokens
from ash.fl.server import Server
from ash.triple import Triple, merge


class SimServer(Server):
    """kg + confidence arm: graph retrieval, triples rendered with confidence."""

    def __init__(self, embedder=None, n_seeds: int = 5, max_hops: int = 2):
        self.kg = KnowledgeGraph(embedder, n_seeds=n_seeds, max_hops=max_hops)

    def aggregate(self, client_triples: dict[str, list[Triple]]) -> None:
        for triples in client_triples.values():
            for t in triples:
                self.kg.add(t.key(), t.confidence)

    @property
    def shared(self) -> dict:
        return self.kg.facts

    def serve(self, state, top_k: int = 3, kinds: tuple | None = None) -> list[Triple]:
        ranked = self.kg.rank(state, kinds=kinds, use_confidence=True, top_k=top_k)
        return [Triple(*key, confidence=merge(self.kg.facts[key])) for key in ranked]


class NoConfidenceServer(SimServer):
    """kg arm: same graph, confidence neither displayed nor used."""

    def serve(self, state, top_k: int = 3, kinds: tuple | None = None) -> list[str]:
        ranked = self.kg.rank(state, kinds=kinds, use_confidence=False, top_k=top_k)
        return [f"({key[0]} {key[1]} {key[2]})" for key in ranked]


class TextMemoryServer:
    """text-only arm: shared free-text memory — no structure, no confidence.

    Agents' notes accumulate as plain sentences; retrieval is lexical token
    overlap only. Content is identical to the KG arms, so the comparison
    isolates the *representation*.
    """

    def __init__(self):
        self.shared: list[str] = []

    def aggregate(self, client_triples: dict[str, list]) -> None:
        """Store each shared item as a plain sentence (str notes or flattened
        Triples — the memory holds unstructured sentences, not facts)."""
        for triples in client_triples.values():
            for t in triples:
                note = t if isinstance(t, str) else f"{t.subject} {t.predicate} {t.object}"
                if note not in self.shared:
                    self.shared.append(note)

    def serve(self, state, top_k: int = 3, kinds: tuple | None = None) -> list[str]:
        """Lexical retrieval over the notes.

        ``kinds`` is accepted for interface parity but ignored — text notes
        carry no kinds (that is part of what the B2 arm ablates away)."""
        query_tokens = _tokens(str(state))
        ranked = sorted(self.shared, key=lambda n: -_match_score([n], query_tokens))
        return ranked[:top_k]
