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
    json_mode: bool = True


class RAGServer(FLServer):

    def __init__(self, cfg: RAGConfig | None = None, engine=None):
        self.cfg = cfg or RAGConfig()
        self.store = NoteStore()
        self.sources: dict[str, set[str]] = {}
        self._seen: set[tuple[str, str]] = set()
        self._engine = engine

    def engine(self):
        if self._engine is None:
            from hipporag.HippoRAG import HippoRAG
            from hipporag.StandardRAG import StandardRAG

            build = StandardRAG if self.cfg.engine == "standard" else HippoRAG
            engine = build(
                save_dir=self.cfg.save_dir,
                llm_model_name=self.cfg.llm_model,
                llm_base_url=self.cfg.llm_base_url,
                embedding_model_name=self.cfg.embedding_model,
                embedding_base_url=self.cfg.embedding_base_url,
                embedding_provider=self.cfg.embedding_provider,
            )
            config = getattr(engine, "global_config", None)
            if config is not None and self.cfg.json_mode:
                config.response_format = {"type": "json_object"}
            self._engine = engine
            log.info("rag: built %s at %s (json mode %s)", self.cfg.engine,
                     self.cfg.save_dir, self.cfg.json_mode)
        return self._engine

    def aggregate(self, contributions: list[dict]) -> dict:
        fresh: list[tuple[str, str]] = []
        for payload in contributions:
            source = payload.get("source", "?")
            for text in payload.get("notes", []):
                if (source, text) not in self._seen:
                    self._seen.add((source, text))
                    fresh.append((source, text))
        if not fresh:
            return self.broadcast()
        usable = [(source, text) for source, text in fresh if self._readable(text)]
        if len(usable) < len(fresh):
            log.warning("rag: skipped %d passage(s) the extractor could not read",
                        len(fresh) - len(usable))
        if usable and self._index([text for _source, text in usable]):
            self._store(usable)
        return self.broadcast()

    def _readable(self, text: str) -> bool:
        openie = getattr(self.engine(), "openie", None)
        if openie is None:
            return True
        from hipporag.utils.misc_utils import compute_mdhash_id

        result = openie.ner(compute_mdhash_id(text, prefix="chunk-"), text)
        return not result.metadata.get("error")

    def _store(self, fresh: list[tuple[str, str]]) -> None:
        for source, text in fresh:
            self.sources.setdefault(text, set()).add(source)
            self.store.add([Note(text, source)])
        log.debug("rag: indexed %d new documents, %d total", len(fresh), len(self.store))

    def _index(self, texts: list) -> bool:
        try:
            self.engine().index(texts)
            return True
        except RuntimeError as err:
            log.warning("rag: %s could not index %d passage(s): %s",
                        self.cfg.engine, len(texts), err)
            return False

    def retrieve(self, terms: Collection[str], k: int = 8,
                 exclude_source: str | None = None) -> list[str]:
        query = " ".join(terms)
        if not query or k <= 0 or not len(self.store):
            return []
        result = self.engine().retrieve([query], num_to_retrieve=len(self.store))
        solutions = result[0] if isinstance(result, tuple) else result
        if not solutions:
            return []
        kept: list[str] = []
        for text in solutions[0].docs:
            if exclude_source is not None and self.sources.get(text, set()) <= {exclude_source}:
                continue
            kept.append(text)
            if len(kept) >= k:
                break
        return kept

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
