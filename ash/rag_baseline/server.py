from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass

from ash.fl.server import FLServer
from ash.logger import get_logger
from ash.text_notes.store import Note, NoteStore

log = get_logger(__name__)


@dataclass
class RAGConfig:
    engine: str = "hipporag"
    save_dir: str = "outputs/rag_baseline"
    llm_model: str = "qwen2.5:7b"
    llm_base_url: str = "http://localhost:11434/v1"
    embedding_model: str = "nomic-embed-text"
    embedding_base_url: str = "http://localhost:11434/v1"
    embedding_provider: str = "openai"


class RAGServer(FLServer):

    def __init__(self, cfg: RAGConfig | None = None, engine=None):
        self.cfg = cfg or RAGConfig()
        self.store = NoteStore()
        self._seen: set[tuple[str, str]] = set()
        self._engine = engine

    def engine(self):
        if self._engine is None:
            from hipporag.HippoRAG import HippoRAG
            from hipporag.StandardRAG import StandardRAG

            build = StandardRAG if self.cfg.engine == "standard" else HippoRAG
            self._engine = build(
                save_dir=self.cfg.save_dir,
                llm_model_name=self.cfg.llm_model,
                llm_base_url=self.cfg.llm_base_url,
                embedding_model_name=self.cfg.embedding_model,
                embedding_base_url=self.cfg.embedding_base_url,
                embedding_provider=self.cfg.embedding_provider,
            )
            log.info("rag: built %s at %s", self.cfg.engine, self.cfg.save_dir)
        return self._engine

    def aggregate(self, contributions: list[dict]) -> dict:
        fresh: list = []
        for payload in contributions:
            source = payload.get("source", "?")
            for text in payload.get("notes", []):
                if (source, text) not in self._seen:
                    self._seen.add((source, text))
                    self.store.add([Note(text, source)])
                    fresh.append(text)
        if fresh:
            self.engine().index(fresh)
            log.debug("rag: indexed %d new documents, %d total", len(fresh), len(self.store))
        return self.broadcast()

    def retrieve(self, terms: Collection[str], k: int = 8) -> list[str]:
        query = " ".join(terms)
        if not query or k <= 0 or not len(self.store):
            return []
        result = self.engine().retrieve([query], num_to_retrieve=k)
        solutions = result[0] if isinstance(result, tuple) else result
        if not solutions:
            return []
        return list(solutions[0].docs)

    def broadcast(self) -> dict:
        return {"notes": len(self.store)}

    def snapshot(self) -> dict:
        return self.store.snapshot()


def demo():
    from types import SimpleNamespace

    class FakeEngine:

        def __init__(self):
            self.docs: list[str] = []

        def index(self, docs):
            self.docs.extend(docs)

        def retrieve(self, queries, num_to_retrieve=None):
            words = set(queries[0].split())
            hits = [d for d in self.docs if words & set(d.split())][: num_to_retrieve or 8]
            return [SimpleNamespace(docs=hits, doc_scores=[1.0] * len(hits))]

    engine = FakeEngine()
    server = RAGServer(engine=engine)
    assert server.retrieve(["n0"], 4) == [], "nothing indexed yet"

    server.aggregate([{"source": "scout", "notes": ["n0 n1", "n2 n3"]},
                      {"source": "committer", "notes": ["n0 n1"]}])
    assert server.broadcast() == {"notes": 3}, "a note sent by two clients is indexed twice"
    assert len(engine.docs) == 3

    server.aggregate([{"source": "scout", "notes": ["n0 n1"]}])
    assert len(engine.docs) == 3, "a note already indexed is not indexed again"

    assert server.retrieve(["n0"], 1) == ["n0 n1"]
    assert server.retrieve(["n0"], 0) == [], "a zero budget returns nothing"
    assert server.retrieve([], 4) == [], "no terms, no query"
    assert len(server.snapshot()["nodes"]) == 3
    print("rag server demo ok: dedupes, indexes once, answers with the engine's documents")


if __name__ == "__main__":
    demo()
