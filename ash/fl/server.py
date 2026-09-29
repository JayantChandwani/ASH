"""Generic federated server interface: communication endpoints only.

The server never sees private client state — only uplink payloads, whose
schema is the method's business (weight dicts, entity rows, ...). These
methods only fix the *directions*:

- ``aggregate``: fuse one payload per client into shared state.
- ``broadcast``: build the downlink message for clients.

Signatures stay open (``*args, **kwargs``) so methods with extra channels
(FedE's lexicon, FedAvg's momentum, ...) don't fight the interface.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


def __getattr__(name: str) -> Any:
    """Lazy compat: old checkpoints unpickle ``ash.fl.server.FedServer``.

    Importing fede at module top would be circular (fede subclasses this
    ABC), so resolve on first access instead.
    """
    if name == "FedServer":
        from ash.fede.server import FedServer
        return FedServer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class FLServer(ABC):
    """Holds shared state; subclass per method (FedE, FedAvg, ...)."""

    @abstractmethod
    def aggregate(self, contributions: Any, *args: Any, **kwargs: Any) -> Any:
        """Fuse per-client payloads into shared state; return it."""
        ...

    @abstractmethod
    def broadcast(self, *args: Any, **kwargs: Any) -> Any:
        """Build the downlink message for clients."""
        ...
