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
from ash.triple import KINDS, Triple, kind_of, merge


@dataclass
class SimServer(Server):
    """In-process aggregation server keyed by exact triple identity."""

    shared: dict[tuple[str, str, str], list[float]] = field(default_factory=dict)

    def aggregate(self, client_triples: dict[str, list[Triple]]) -> None:
        for triples in client_triples.values():
            for t in triples:
                self.shared.setdefault(t.key(), []).append(t.confidence)

    def serve(self, state, top_k: int = 3, kinds: tuple | None = None) -> list[Triple]:
        """Return the top-k triples for ``state``, ranked confidence-aware.

        Primary rank: token overlap with the query; ties are broken by
        confidence (high-confidence facts win slots), and the returned context
        is ordered by confidence descending (LLMs weight earlier context more).
        With ``kinds`` set (subset of :data:`ash.triple.KINDS`), only facts of
        those kinds are considered (Axis-2 type ablations).

        ``state`` may be a string or an object with a ``__str__`` (e.g. a numpy
        observation); we fall back to its tokenization.
        """
        query_tokens = _tokens(str(state))
        ranked = sorted(
            self.shared.keys(),
            key=lambda k: (-_overlap(k, query_tokens), -merge(self.shared[k])))
        if kinds:
            ranked = [k for k in ranked if kind_of(k[1]) in kinds]
        # ranked order == injection order: relevance primary, confidence
        # breaks ties and orders equally-relevant facts first
        return [Triple(*key, confidence=merge(self.shared[key]))
                for key in ranked[:top_k]]


class NoConfidenceServer(SimServer):
    """B4 baseline: same KG (dedup + structure), uncertainty stripped.

    Serves plain ``(s p o)`` strings, ranked by overlap only — confidence has
    no influence here, in ranking or display (the ablation control).
    """

    def serve(self, state, top_k: int = 3, kinds: tuple | None = None) -> list[str]:
        """Same selection as SimServer (overlap-ranked, kind-filtered), with
        confidence neither displayed nor used."""
        query_tokens = _tokens(str(state))
        ranked = sorted(self.shared.keys(), key=lambda k: -_overlap(k, query_tokens))
        if kinds:
            ranked = [k for k in ranked if kind_of(k[1]) in kinds]
        return [f"({key[0]} {key[1]} {key[2]})" for key in ranked[:top_k]]


class TextMemoryServer:
    """B2 baseline: shared free-text memory — no structure, no confidence.

    Agents' triples are flattened to sentences on arrival; retrieval is plain
    token overlap over the notes. Content is identical to the KG arms, so the
    comparison isolates the *representation* (graph + confidence vs flat text).
    """

    def __init__(self):
        self.shared: list[str] = []

    def aggregate(self, client_triples: dict[str, list]) -> None:
        """Store each shared item as a plain sentence.

        Accepts raw ``str`` notes (proper text mode) or Triples (flattened) —
        either way the memory holds unstructured sentences, not facts.
        """
        for triples in client_triples.values():
            for t in triples:
                note = t if isinstance(t, str) else f"{t.subject} {t.predicate} {t.object}"
                if note not in self.shared:
                    self.shared.append(note)

    def serve(self, state, top_k: int = 3, kinds: tuple | None = None) -> list[str]:
        """Plain token-overlap retrieval over the notes.

        ``kinds`` is accepted for interface parity but ignored — text notes
        carry no kinds (that is part of what the B2 arm ablates away)."""
        query_tokens = _tokens(str(state))
        ranked = sorted(self.shared, key=lambda n: -len(_tokens(n) & query_tokens))
        return ranked[:top_k]


def _tokens(s: str) -> set[str]:
    return set(s.lower().replace("_", " ").replace(",", " ").split())


def _overlap(key, query_tokens: set[str]) -> int:
    """Count shared tokens between a triple's entities/predicate and the query."""
    key_tokens = set()
    for part in key:
        key_tokens |= _tokens(part)
    return len(key_tokens & query_tokens)
