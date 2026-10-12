from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


def __getattr__(name: str) -> Any:
    if name == "FedClient":
        from ash.fede.client import FedClient
        return FedClient
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class FLClient(ABC):

    name: str

    @abstractmethod
    def fit(self, *args: Any, **kwargs: Any) -> Any:
        ...

    @abstractmethod
    def send(self) -> Any:
        ...

    @abstractmethod
    def receive(self, message: Any) -> None:
        ...
