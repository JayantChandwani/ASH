from __future__ import annotations

from collections.abc import Callable, Collection
from typing import Any

from ash.kg import KGStore, Triple
from ash.retrieval import Retriever, newest, tokens

Encoder = Callable[[list[str]], dict]


class DenseRetriever(Retriever[Triple]):

    def __init__(self, store: KGStore, encode_fn: Encoder, cache: dict[str, Any] | None = None):
        self.store = store
        self.encode_fn = encode_fn
        self._vectors: dict[str, Any] = {} if cache is None else cache

    def _embed(self, texts: list[str]) -> None:
        missing = [text for text in dict.fromkeys(texts) if text not in self._vectors]
        if missing:
            self._vectors.update(self.encode_fn(missing))

    def retrieve(self, terms: Collection[str], k: int = 8) -> list[Triple]:
        facts = self.store.triples
        if k <= 0 or not facts:
            return []
        wanted = tokens(" ".join(terms))
        if not wanted:
            return newest(facts, k)
        query_text = " ".join(dict.fromkeys(t for term in terms for t in tokens(term)))
        lines = [str(fact) for fact in facts]
        self._embed([query_text, *lines])
        query = self._vectors[query_text]
        scored = []
        for position, line in enumerate(lines):
            vector = self._vectors[line]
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
    assert len(retriever.retrieve(["nothing here"], k=2)) == 2, \
        "dense always ranks by meaning, so it only falls back to the newest facts with no terms"
    assert retriever.retrieve([], k=1) == newest(store.triples, 1)
    assert retriever.retrieve(["mug"], k=0) == []
    assert DenseRetriever(KGStore(), encode).retrieve(["mug"]) == []

    calls: list[list[str]] = []

    def counting(names: list[str]) -> dict:
        calls.append(list(names))
        return encode(names)

    shared: dict = {}
    DenseRetriever(store, counting, shared).retrieve(["mug"], k=2)
    assert len(calls) == 1 and len(calls[0]) == 4, "the query and three lines in one call"
    grown = KGStore([mug, pen, fridge, Triple("cup 1", "inReceptacle", "desk 1")])
    DenseRetriever(grown, counting, shared).retrieve(["mug"], k=2)
    assert calls[1] == ["(cup 1, inReceptacle, desk 1)"], \
        "a retriever rebuilt next round reuses the cache and embeds only the new line"
    print("dense demo ok: fact lines embedded once, ranked by cosine, newest as the fallback")


if __name__ == "__main__":
    demo()
