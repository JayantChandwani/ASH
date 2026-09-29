"""Generic KG interface: the seam alignment and retrieval build on.

``Triple`` is the shared fact shape. ``KGStore`` is the data contract: add
facts, read them back. Alignment (who is who across clients) and retrieval
(what matters right now) only ever touch a ``KGStore`` — never a concrete
graph, and never each other, so both stay swappable and separately testable.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class Triple:
    """One relational fact with a confidence in [0, 1]."""

    subject: str
    predicate: str
    object: str
    confidence: float = 1.0

    def key(self) -> tuple[str, str, str]:
        """The identity of the fact (s, p, o) — used for exact dedup."""
        return (self.subject, self.predicate, self.object)


def as_triple(t: Triple | tuple) -> Triple:
    """Normalize ``Triple`` or a 3/4-tuple into a ``Triple``."""
    if isinstance(t, Triple):
        return t
    return Triple(*t)


class KGStore(ABC):
    """Fact storage behind ``add``/``triples``/``entities``. No geometry,
    no retrieval, no alignment — just the data both of those read."""

    @abstractmethod
    def add(self, triples: Iterable[Triple | tuple]) -> None:
        """Append facts (duplicates kept; dedup is the caller's choice)."""
        ...

    @property
    @abstractmethod
    def triples(self) -> list[Triple]:
        """All stored facts, insertion order."""
        ...

    @property
    @abstractmethod
    def entities(self) -> list[str]:
        """Distinct triple endpoints, first-seen order."""
        ...


class MemoryStore(KGStore):
    """List-backed store: enough to test alignment/retrieval in isolation."""

    def __init__(self, triples: Iterable[Triple | tuple] = ()):
        self._triples: list[Triple] = []
        self.add(triples)

    def add(self, triples: Iterable[Triple | tuple]) -> None:
        self._triples.extend(as_triple(t) for t in triples)

    @property
    def triples(self) -> list[Triple]:
        return list(self._triples)

    @property
    def entities(self) -> list[str]:
        seen: list[str] = []
        for t in self._triples:
            for e in (t.subject, t.object):
                if e not in seen:
                    seen.append(e)
        return seen
