"""Server interface for ASH federated learning.

A :class:`Server` collects triples from all clients, merges them into a shared
global knowledge graph (dedup + conflict resolution), and answers retrieval
queries from clients. Pure ABC — no HeMAC or LLM coupling; implementations in
:mod:`ash.fl.simulation`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from ash.triple import Triple


class Server(ABC):
    """Abstract federal server."""

    @abstractmethod
    def aggregate(self, client_triples: dict[str, list[Triple]]) -> None:
        """Merge triples from each client (keyed by client name) into the shared KG.

        Equivalent facts from different clients should be deduplicated and their
        confidences resolved into a single entry.
        """

    @abstractmethod
    def serve(self, state, top_k: int) -> list[Triple]:
        """Retrieve the ``top_k`` triples from the shared KG most relevant to ``state``."""
