"""A small JSON-backed cosine vector store."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from app.rag.chunker import Chunk
from app.rag.embeddings import HashingEmbedder


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float

    def to_dict(self) -> dict:
        return {**self.chunk.to_dict(), "score": round(self.score, 6)}


class VectorStore:
    VERSION = 1

    def __init__(self, embedder: HashingEmbedder | None = None) -> None:
        self.embedder = embedder or HashingEmbedder()
        self._items: list[tuple[Chunk, list[float]]] = []

    def build(self, chunks: list[Chunk]) -> None:
        vectors = self.embedder.embed_many([chunk.text for chunk in chunks])
        self._items = list(zip(chunks, vectors, strict=True))

    def search(self, query: str, top_k: int = 3, min_score: float = 0.0) -> list[SearchResult]:
        if not query.strip():
            raise ValueError("query cannot be empty")
        if top_k < 1:
            raise ValueError("top_k must be positive")
        query_vector = self.embedder.embed(query)
        scored = [SearchResult(chunk, sum(a * b for a, b in zip(query_vector, vector))) for chunk, vector in self._items]
        scored.sort(key=lambda result: (-result.score, result.chunk.id))
        return [result for result in scored if result.score >= min_score][:top_k]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": self.VERSION,
            "dimension": self.embedder.dimension,
            "items": [{"chunk": chunk.to_dict(), "vector": vector} for chunk, vector in self._items],
        }
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> VectorStore:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("version") != cls.VERSION:
            raise ValueError("unsupported index version; rebuild the RAG index")
        store = cls(HashingEmbedder(int(payload["dimension"])))
        store._items = [(Chunk(**item["chunk"]), item["vector"]) for item in payload["items"]]
        return store
