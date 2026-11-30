from __future__ import annotations

from collections.abc import Collection

from ash.kg import KGStore, Triple
from ash.retrieval import Retriever, newest, tokens
from ash.text_notes.bm25 import bm25_scores


class BM25FactRetriever(Retriever[Triple]):

    def __init__(self, store: KGStore, k1: float = 1.5, b: float = 0.75):
        self.store = store
        self.k1 = k1
        self.b = b

    def retrieve(self, terms: Collection[str], k: int = 8) -> list[Triple]:
        facts = self.store.triples
        if k <= 0 or not facts:
            return []
        wanted = tokens(" ".join(terms))
        if not wanted:
            return newest(facts, k)
        scores = bm25_scores([str(fact) for fact in facts], wanted, self.k1, self.b)
        scored = [(-score, i) for i, score in enumerate(scores) if score > 0]
        return [facts[i] for _, i in sorted(scored)[:k]] if scored else newest(facts, k)


def demo():
    mug = Triple("mug 1", "inReceptacle", "desk 1")
    pen = Triple("pen 1", "inReceptacle", "desk 1")
    fridge = Triple("mug 1", "inReceptacle", "fridge 1")
    store = KGStore([mug, pen, fridge])
    retriever = BM25FactRetriever(store)

    assert retriever.retrieve(["mug"], k=8)[0] in (mug, fridge), "both mug facts mention it"
    assert set(retriever.retrieve(["mug"], k=8)) == {mug, fridge}, "the pen does not match"
    assert retriever.retrieve(["nothing"], k=2) == newest(store.triples, 2), \
        "no match: the newest facts come back"
    assert retriever.retrieve([], k=1) == newest(store.triples, 1)
    assert retriever.retrieve(["mug"], k=0) == []
    assert BM25FactRetriever(KGStore()).retrieve(["mug"]) == []
    assert retriever.retrieve(["fridge"], k=1) == [fridge]
    print("bm25 facts demo ok: facts as lines, term weights, newest when nothing matches")


if __name__ == "__main__":
    demo()
