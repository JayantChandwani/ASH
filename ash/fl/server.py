from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class FLServer(ABC):

    @abstractmethod
    def aggregate(self, contributions: Any, *args: Any, **kwargs: Any) -> Any:
        ...

    @abstractmethod
    def broadcast(self, *args: Any, **kwargs: Any) -> Any:
        ...
