"""Retrieval: what matters right now.

A ``Retriever`` is bound to one ``KGStore`` and ranks its facts against a
bag of query terms (derived from the agent's situation however the caller
likes — endpoints of current triples, raw text tokens, ...). It reads one
store and returns ranked facts — it never touches alignment. Concrete
implementations live in their own packages (e.g. ``global_alignment``).
"""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Collection

from ash.kg import Triple


def tokens(text: str) -> set[str]:
    """Lowercase alphanumeric tokens (shared by implementations)."""
    return set(re.findall(r"[a-z0-9]+", text.lower()))


class Retriever(ABC):
    """Ranked facts for a query, best first."""

    @abstractmethod
    def retrieve(self, terms: Collection[str], k: int = 8) -> list[Triple]:
        """Top-``k`` facts matching ``terms`` (``confidence`` carries the score)."""
        ...
