"""High-level API for building and querying the business knowledge index."""

from __future__ import annotations

from pathlib import Path

from app.rag.chunker import load_knowledge
from app.rag.vector_store import VectorStore

APP_DIR = Path(__file__).resolve().parents[1]
DEFAULT_KNOWLEDGE_DIR = APP_DIR / "data" / "knowledge"
DEFAULT_INDEX_PATH = APP_DIR / "data" / "index" / "knowledge_index.json"


class RAGService:
    def __init__(self, knowledge_dir: Path = DEFAULT_KNOWLEDGE_DIR, index_path: Path = DEFAULT_INDEX_PATH) -> None:
        self.knowledge_dir = Path(knowledge_dir)
        self.index_path = Path(index_path)
        self._store: VectorStore | None = None

    def build_index(self) -> int:
        chunks = load_knowledge(self.knowledge_dir)
        if not chunks:
            raise ValueError(f"no Markdown knowledge documents found in {self.knowledge_dir}")
        store = VectorStore()
        store.build(chunks)
        store.save(self.index_path)
        self._store = store
        return len(chunks)

    def _get_store(self) -> VectorStore:
        if self._store is None:
            if not self.index_path.exists():
                self.build_index()
            else:
                self._store = VectorStore.load(self.index_path)
        return self._store

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        return [result.to_dict() for result in self._get_store().search(query, top_k=top_k)]
