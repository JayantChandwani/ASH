from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Collection
from typing import Generic, TypeVar

T = TypeVar("T")


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def tokens(text: str) -> set[str]:
    return set(words(text))


class Retriever(ABC, Generic[T]):

    @abstractmethod
    def retrieve(self, terms: Collection[str], k: int = 8) -> list[T]:
        ...
