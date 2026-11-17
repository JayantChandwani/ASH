from __future__ import annotations

from collections.abc import Collection

from ash.kg import KGStore, Triple
from ash.retrieval import Retriever, newest, tokens


class LookupRetriever(Retriever[Triple]):

    def __init__(self, store: KGStore):
        self.store = store

    def retrieve(self, terms: Collection[str], k: int = 8) -> list[Triple]:
        wanted = tokens(" ".join(terms))
        if k <= 0:
            return []
        ranked = []
        for position, fact in enumerate(self.store.triples):
            matches = len((tokens(fact.subject) | tokens(fact.object)) & wanted)
            if matches:
                ranked.append((matches, position, fact))
        if not ranked:
            return newest(self.store.triples, k)
        ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [fact for _, _, fact in ranked[:k]]


def demo():
    store = KGStore([Triple("n0", "CONNECTED_TO", "n1"),
                     Triple("n0", "HAS_STATE", "Yes"),
                     Triple("n1", "HAS_STATE", "No"),
                     Triple("n2", "CONNECTED_TO", "n3"),
                     Triple("n0", "CONNECTED_TO", "n4")])
    lookup = LookupRetriever(store)

    found = lookup.retrieve(["n0", "n1", "n4"], k=3)
    assert found == [Triple("n0", "CONNECTED_TO", "n4"), Triple("n0", "CONNECTED_TO", "n1"),
                     Triple("n1", "HAS_STATE", "No")], found
    assert Triple("n2", "CONNECTED_TO", "n3") not in lookup.retrieve(["n0", "n1"], k=10), \
        "while something matches, a fact about no queried entity is never returned"
    assert lookup.retrieve(["n0", "n1"], k=2)[0].predicate == "CONNECTED_TO", \
        "a fact linking two queried entities ranks above an answer value"

    house = LookupRetriever(KGStore([Triple("mug 2", "inReceptacle", "shelf 1"),
                                     Triple("book 1", "inReceptacle", "bed 1")]))
    assert house.retrieve(["put", "mug", "desk"]) == [Triple("mug 2", "inReceptacle", "shelf 1")], \
        "a task word finds the numbered instance"
    assert lookup.retrieve(["n9"], k=2) == [Triple("n0", "CONNECTED_TO", "n4"),
                                            Triple("n2", "CONNECTED_TO", "n3")], \
        "when nothing matches, the newest facts come back, newest first"
    assert lookup.retrieve([], k=1) == [Triple("n0", "CONNECTED_TO", "n4")]
    assert lookup.retrieve(["n0"], k=0) == [] and LookupRetriever(KGStore()).retrieve(["n0"]) == []
    print("lookup demo ok: facts about queried entities first, more matches first, newest breaks "
          "ties, newest facts when nothing matches")


if __name__ == "__main__":
    demo()
