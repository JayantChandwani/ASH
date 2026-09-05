"""Client interface for ASH federated learning.

A :class:`Client` is ONE agent of the shared world (not the owner of the
environment or the episode loop — the orchestrator drives those). It
participates in the federated loop via four methods:

1. :meth:`act` — pick an action when it's this agent's turn.
2. :meth:`record` — privately accumulate its own transitions (never shared raw).
3. :meth:`share` — distil recorded experience into triples; only triples leave.
4. :meth:`query` — fetch shared triples relevant to a state (RAG pull).

Pure ABC: no imports from HeMAC, the LLM SDK, or the simulation. Implementations
live in :mod:`ash.fl.simulation`; a distributed testbed would implement these
same methods over the wire.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from ash.triple import Triple


class Client(ABC):
    """Abstract federal client — one agent's view over the shared environment."""

    name: str  # agent name, e.g. "drone_0"

    @abstractmethod
    def act(self, obs, agent) -> object:
        """Choose an action for the given observation when this agent is active."""

    @abstractmethod
    def record(self, transition) -> None:
        """Record one of this agent's own transitions (private experience)."""

    @abstractmethod
    def share(self) -> list[Triple]:
        """Distil recorded experience into triples and return them.

        Raw transitions must never leave the client; they are consumed here.
        """

    @abstractmethod
    def query(self, state) -> list[Triple]:
        """Return triples (from the shared KG) relevant to ``state``."""
