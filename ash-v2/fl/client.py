"""Generic federated client interface: communication endpoints only.

A client owns private state (a KG, weights, anything) that never leaves.
What leaves, and in what shape, is entirely up to the subclass — these
methods only fix the *directions* of communication:

- ``receive``: adopt a server downlink ( weights, entity table, anything).
- ``fit``: local computation (training, extraction, ...). Signature is open
  (``*args, **kwargs``) so non-simulation datasets fit too.
- ``send``: build the uplink payload. Only this leaves the client.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


def __getattr__(name: str) -> Any:
    """Lazy compat: old checkpoints unpickle ``ash.fl.client.FedClient``.

    Importing fede here at module top would be circular (fede subclasses
    this ABC), so resolve on first access instead.
    """
    if name == "FedClient":
        from ash.fede.client import FedClient
        return FedClient
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class FLClient(ABC):
    """One participant. Subclass per method (FedE, ...) and per dataset.

    ``name`` is a plain instance attribute set by the subclass ``__init__``
    (kept as an attribute — not a property — so old pickles whose
    ``__dict__`` holds ``'name'`` still unpickle).
    """

    name: str

    @abstractmethod
    def fit(self, *args: Any, **kwargs: Any) -> Any:
        """Local computation; returns whatever the method/dataset needs."""
        ...

    @abstractmethod
    def send(self) -> Any:
        """Uplink payload for the server. Only this leaves the client."""
        ...

    @abstractmethod
    def receive(self, message: Any) -> None:
        """Adopt a server broadcast."""
        ...
