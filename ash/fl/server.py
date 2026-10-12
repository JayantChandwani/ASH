from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


def __getattr__(name: str) -> Any:
    if name == "FedServer":
        from ash.fede.server import FedServer
        return FedServer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class FLServer(ABC):

    @abstractmethod
    def aggregate(self, contributions: Any, *args: Any, **kwargs: Any) -> Any:
        ...

    @abstractmethod
    def broadcast(self, *args: Any, **kwargs: Any) -> Any:
        ...
