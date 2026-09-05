"""In-process Server implementation.

Collects triples from clients, merges them into a global KG by:

- **Dedup**: group by exact ``(subject, predicate, object)`` key (phase 2 will
  add semantic clustering / LLM merging so ``heavy_fragile`` == ``fragile_heavy``).
- **Conflict resolution**: average the confidences across clients for the same
  fact. (Relative-weight by client later once reliability is tracked.)
- **Serve**: top-k retrieval by exact entity-token overlap with the query — a
  lightweight stand-in for embedding similarity (Phase 3).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ash.fl.server import Server
from ash.triple import Triple, merge


@dataclass
class SimServer(Server):
    """In-process aggregation server keyed by exact triple identity."""

    shared: dict[tuple[str, str, str], list[float]] = field(default_factory=dict)

    def aggregate(self, client_triples: dict[str, list[Triple]]) -> None:
        for triples in client_triples.values():
            for t in triples:
                self.shared.setdefault(t.key(), []).append(t.confidence)

    def serve(self, state, top_k: int = 3) -> list[Triple]:
        """Return the top-k triples ranked by token overlap with ``state``.

        ``state`` may be a string or an object with a ``__str__`` (e.g. a numpy
        observation); we fall back to its tokenization.
        """
        query_tokens = _tokens(str(state))
        ranked = sorted(self.shared.keys(), key=lambda k: -_overlap(k, query_tokens))
        out = []
        for key in ranked[:top_k]:
            confs = self.shared[key]
            out.append(Triple(*key, confidence=merge(confs)))
        return out


def _tokens(s: str) -> set[str]:
    return set(s.lower().replace("_", " ").replace(",", " ").split())


def _overlap(key, query_tokens: set[str]) -> int:
    """Count shared tokens between a triple's entities/predicate and the query."""
    key_tokens = set()
    for part in key:
        key_tokens |= _tokens(part)
    return len(key_tokens & query_tokens)
