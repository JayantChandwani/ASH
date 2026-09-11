"""Semantic embeddings via any OpenAI-compatible endpoint (local Ollama).

Used by the KG retrieval to score triples beyond lexical token overlap:
triples are embedded once when they arrive at the server, the query is
embedded per retrieval, and ranking blends lexical and cosine similarity.
Failures raise loudly (research surface — no silent degradation)."""

from __future__ import annotations

import numpy as np

from ash.utils.settings import LLMSettings


class Embedder:
    """Cached text -> normalized-vector embedder.

    No guardrails (research surface): endpoint failures raise loudly —
    callers should not silently degrade to lexical-only retrieval.
    """

    def __init__(self, settings: LLMSettings):
        from openai import OpenAI

        self._client = OpenAI(base_url=settings.base_url, api_key=settings.api_key)
        self._model = settings.embedding_model
        self._cache: dict[str, np.ndarray] = {}

    def embed(self, text: str):
        """Return a unit-norm vector for ``text`` (cached per exact string)."""
        if text in self._cache:
            return self._cache[text]
        reply = self._client.embeddings.create(model=self._model, input=text[:512])
        vec = np.asarray(reply.data[0].embedding, dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec = vec / norm
        self._cache[text] = vec
        return vec
