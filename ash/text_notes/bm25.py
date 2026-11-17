from __future__ import annotations

import math
from collections import Counter
from collections.abc import Collection

from ash.retrieval import Retriever, newest, tokens, words
from ash.text_notes.store import Note, NoteStore


class BM25Retriever(Retriever[Note]):

    def __init__(self, store: NoteStore, k1: float = 1.5, b: float = 0.75):
        self.store = store
        self.k1 = k1
        self.b = b

    def retrieve(self, terms: Collection[str], k: int = 8,
                 exclude_source: str | None = None) -> list[Note]:
        wanted = tokens(" ".join(terms))
        notes = [n for n in self.store.items if n.source != exclude_source] \
            if exclude_source is not None else self.store.items
        if k <= 0 or not notes:
            return []
        if not wanted:
            return newest(notes, k)
        counts = [Counter(words(n.text)) for n in notes]
        lengths = [sum(c.values()) for c in counts]
        average = sum(lengths) / len(lengths) or 1.0
        idf = {t: math.log(1 + (len(notes) - df + 0.5) / (df + 0.5))
               for t in wanted for df in [sum(1 for c in counts if t in c)]}
        scored = []
        for i, (count, length) in enumerate(zip(counts, lengths, strict=True)):
            score = sum(idf[t] * count[t] * (self.k1 + 1)
                        / (count[t] + self.k1 * (1 - self.b + self.b * length / average))
                        for t in wanted if count[t])
            if score > 0:
                scored.append((-score, i))
        return [notes[i] for _, i in sorted(scored)[:k]] if scored else newest(notes, k)


def demo():
    store = NoteStore([Note("n0 is connected to n1 and n2", "scout"),
                       Note("n3 answered Yes", "committer"),
                       Note("n0 n0 n0 again n0", "scout"),
                       Note("nothing relevant here", "scout")])
    hits = BM25Retriever(store).retrieve(["n0"], k=8)
    assert [h.text for h in hits] == ["n0 n0 n0 again n0", "n0 is connected to n1 and n2"]
    assert BM25Retriever(store).retrieve(["n3"], k=8) == [store.items[1]]
    assert BM25Retriever(store).retrieve(["n0", "n3"], k=1) == [store.items[1]], \
        "the rarer term outweighs a repeated common one"
    assert BM25Retriever(store).retrieve(["missing"], k=2) == [store.items[3], store.items[2]], \
        "when nothing matches, the newest notes come back, newest first"
    assert BM25Retriever(store).retrieve([], k=1) == [store.items[3]]
    assert BM25Retriever(store).retrieve(["missing"], exclude_source="scout") == [store.items[1]], \
        "the fallback never returns the asker's own notes"
    assert BM25Retriever(NoteStore()).retrieve(["n0"]) == []
    assert BM25Retriever(store).retrieve(["n0"], k=0) == []
    print("bm25 demo ok: ranks by term weight, respects k, newest notes when nothing matches")


if __name__ == "__main__":
    demo()
