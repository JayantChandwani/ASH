from __future__ import annotations

from collections.abc import Callable, Collection
from typing import Any

from ash.kg import KGStore, Triple
from ash.retrieval import Retriever, newest, tokens

Encoder = Callable[[list[str]], dict]


class DenseRetriever(Retriever[Triple]):

    def __init__(self, store: KGStore, encode_fn: Encoder):
        self.store = store
        self.encode_fn = encode_fn
        self._vectors: dict[str, Any] = {}

    def _vector(self, text: str) -> Any:
        if text not in self._vectors:
            self._vectors[text] = self.encode_fn([text])[text]
        return self._vectors[text]

    def retrieve(self, terms: Collection[str], k: int = 8) -> list[Triple]:
        facts = self.store.triples
        if k <= 0 or not facts:
            return []
        wanted = tokens(" ".join(terms))
        if not wanted:
            return newest(facts, k)
        query = self._vector(" ".join(sorted(wanted)))
        scored = []
        for position, fact in enumerate(facts):
            vector = self._vector(str(fact))
            similarity = float(query @ vector / (query.norm() * vector.norm()).clamp(min=1e-9))
            if similarity > 0:
                scored.append((-similarity, position))
        return [facts[i] for _, i in sorted(scored)[:k]] if scored else newest(facts, k)


def demo():
    import torch

    def encode(names: list[str]) -> dict:
        return {name: torch.tensor([float(name.count(word))
                                    for word in ("mug", "pen", "desk", "fridge")] + [1.0])
                for name in names}

    mug = Triple("mug 1", "inReceptacle", "desk 1")
    pen = Triple("pen 1", "inReceptacle", "desk 1")
    fridge = Triple("mug 1", "inReceptacle", "fridge 1")
    store = KGStore([mug, pen, fridge])
    retriever = DenseRetriever(store, encode)

    assert set(retriever.retrieve(["mug"], k=2)) == {mug, fridge}, \
        "the mug facts rank above the pen"
    assert retriever.retrieve(["fridge"], k=1) == [fridge]
    assert retriever.retrieve(["nothing here"], k=2) == newest(store.triples, 2), \
        "no term in common: the newest facts come back"
    assert retriever.retrieve([], k=1) == newest(store.triples, 1)
    assert retriever.retrieve(["mug"], k=0) == []
    assert DenseRetriever(KGStore(), encode).retrieve(["mug"]) == []

    calls = []

    def counting(names: list[str]) -> dict:
        calls.extend(names)
        return encode(names)

    cached = DenseRetriever(store, counting)
    cached.retrieve(["mug"], k=2)
    first = len(calls)
    cached.retrieve(["mug"], k=2)
    assert len(calls) == first, "each fact line is embedded once and then cached"
    print("dense demo ok: fact lines embedded once, ranked by cosine, newest as the fallback")
