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


QUERY_STOPWORDS = frozenset({
    "the", "and", "for", "with", "you", "are", "your", "this", "that", "from", "have",
    "has", "had", "was", "were", "will", "would", "should", "could", "can", "cannot",
    "not", "but", "its", "it's", "what", "which", "who", "how", "when", "where", "why",
    "all", "any", "some", "more", "most", "other", "such", "only", "own", "same",
    "than", "too", "very", "one", "two", "our", "out", "off", "over", "under", "again",
    "then", "them", "they", "their", "there", "here", "into", "onto", "about", "also",
    "just", "next", "first", "now", "still", "need", "needs", "want", "wants", "get",
    "got", "let", "lets", "use", "using", "make", "made", "know", "known", "see",
    "seen", "look", "looking", "find", "found", "try", "trying", "going", "goes", "go",
    "done", "do", "does", "did", "yet", "sure", "must", "might", "may", "each", "both",
})
SELF_TERMS = 20


def self_terms(*texts: str | None, limit: int = SELF_TERMS) -> list[str]:
    found: dict[str, None] = {}
    for text in texts:
        for word in words(text or ""):
            if word in QUERY_STOPWORDS:
                continue
            if any(c.isdigit() for c in word) or len(word) >= 3:
                found.setdefault(word)
    return list(found)[:limit]


def newest(items: list[T], k: int) -> list[T]:
    return list(reversed(items[-k:])) if k > 0 else []


class Retriever(ABC, Generic[T]):

    @abstractmethod
    def retrieve(self, terms: Collection[str], k: int = 8) -> list[T]:
        ...


def demo():
    assert self_terms("Buy a double-sided 28x28 pillow under $50") == [
        "buy", "double", "sided", "28x28", "pillow", "50"], \
        self_terms("Buy a double-sided 28x28 pillow under $50")
    assert self_terms("put a cool mug 1 in coffeemachine 1") == [
        "put", "cool", "mug", "1", "coffeemachine"], "digits stay, short filler goes"
    assert self_terms(None, "") == [], "no goal yet means no extra terms"
    assert len(self_terms(" ".join(f"word{i}" for i in range(50)))) == SELF_TERMS
    print("retrieval demo ok: the agent's own goal becomes search terms, "
          "without filler words, digits kept, capped")


if __name__ == "__main__":
    demo()
