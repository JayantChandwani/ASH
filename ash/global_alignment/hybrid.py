from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import cast

from ash.kg import Triple
from ash.retrieval import Retriever

RRF_K = 60


class FusedRetriever(Retriever[Triple]):

    def __init__(self, retrievers: Sequence[Retriever[Triple]], rrf_k: int = RRF_K):
        self.retrievers = list(retrievers)
        self.rrf_k = rrf_k

    def retrieve(self, terms: Collection[str], k: int = 8) -> list[Triple]:
        if k <= 0:
            return []
        scores: dict[Triple, float] = {}
        first_seen: dict[Triple, int] = {}
        for retriever in self.retrievers:
            for rank, fact in enumerate(retriever.retrieve(terms, k=max(k, 8)), start=1):
                scores[fact] = scores.get(fact, 0.0) + 1.0 / (self.rrf_k + rank)
                first_seen.setdefault(fact, len(first_seen))
        ranked = sorted(scores, key=lambda fact: (-scores[fact], first_seen[fact]))
        return ranked[:k]


def demo():
    from ash.kg import KGStore

    a = Triple("mug 1", "inReceptacle", "desk 1")
    b = Triple("pen 1", "inReceptacle", "desk 1")
    c = Triple("cup 1", "inReceptacle", "shelf 1")

    class Fixed:
        def __init__(self, order: list[Triple]) -> None:
            self.order = order

        def retrieve(self, terms: Collection[str], k: int = 8) -> list[Triple]:
            return self.order[:k]

    def fixed(order: list[Triple]) -> Retriever[Triple]:
        return cast(Retriever[Triple], Fixed(order))

    both = FusedRetriever([fixed([b, a]), fixed([a, c])])
    assert both.retrieve(["mug"], k=3)[0] is a, \
        "a fact both retrievers rank high beats one only a single retriever likes"
    assert set(both.retrieve(["mug"], k=3)) == {a, b, c}
    assert len(both.retrieve(["mug"], k=2)) == 2
    assert both.retrieve(["mug"], k=0) == []

    one = FusedRetriever([fixed([c]), fixed([])])
    assert one.retrieve(["cup"], k=2) == [c], "a single ranking still answers"

    empty = FusedRetriever([])
    assert empty.retrieve(["mug"], k=2) == []

    fine = FusedRetriever([fixed([b]), fixed([a])], rrf_k=0)
    assert fine.retrieve(["mug"], k=2) == [b, a], "a tie falls back to who was seen first"

    from ash.global_alignment.bm25 import BM25FactRetriever
    from ash.global_alignment.dense import DenseRetriever

    real = FusedRetriever([BM25FactRetriever(KGStore([a, b])),
                           DenseRetriever(KGStore([a, b]), _encode)])
    assert real.retrieve(["mug"], k=2)[0] is a, "BM25 and dense together, over a real store"
    print("hybrid demo ok: two rankings fused by 1 / (60 + rank), a fact both like winning")


def _encode(texts: list[str]) -> dict:
    import torch

    return {text: torch.tensor([float(text.count(word)) for word in ("mug", "pen")] + [1.0])
            for text in texts}


if __name__ == "__main__":
    demo()
