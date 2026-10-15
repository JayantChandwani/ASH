from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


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
