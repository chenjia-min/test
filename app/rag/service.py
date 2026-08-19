"""RAG检索服务。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from app.rag.chunker import load_knowledge
from app.rag.vector_store import VectorStore

APP_DIR = Path(__file__).resolve().parents[1]

DEFAULT_KNOWLEDGE_DIR = (
    APP_DIR / "data" / "knowledge"
)

DEFAULT_INDEX_PATH = (
    APP_DIR / "data" / "index" / "knowledge_index.json"
)

DEFAULT_SCORE_THRESHOLD = 0.52


@dataclass(frozen=True)
class RetrievalResult:
    """一次完整的RAG检索结果。"""

    query: str
    refused: bool
    answer: str
    citations: list[dict]
    results: list[dict]

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "refused": self.refused,
            "answer": self.answer,
            "citations": self.citations,
            "results": self.results,
        }
    


class RAGService:
    """负责构建索引和检索文档。"""

    def __init__(
        self,
        knowledge_dir: Path = DEFAULT_KNOWLEDGE_DIR,
        index_path: Path = DEFAULT_INDEX_PATH,
    ) -> None:
        self.knowledge_dir = Path(knowledge_dir)
        self.index_path = Path(index_path)
        self._store: VectorStore | None = None

    def build_index(self) -> int:
        """读取业务文档并创建索引。"""

        chunks = load_knowledge(
            self.knowledge_dir,
            max_chars=500,
            overlap=60,
        )

        if not chunks:
            raise ValueError(
                f"没有找到Markdown文档："
                f"{self.knowledge_dir}"
            )

        store = VectorStore()
        store.build(chunks)
        store.save(self.index_path)

        self._store = store

        return len(chunks)

    def _get_store(self) -> VectorStore:
        """获取向量库，必要时从文件加载。"""

        if self._store is not None:
            return self._store

        if not self.index_path.exists():
            self.build_index()
        else:
            self._store = VectorStore.load(
                self.index_path
            )

        if self._store is None:
            raise RuntimeError("向量库加载失败")

        return self._store

    def search(
        self,
        query: str,
        top_k: int = 3,
    ) -> list[dict]:
        """返回Top-K检索结果。"""

        results = self._get_store().search(
            query=query,
            top_k=top_k,
        )

        return [
            result.to_dict()
            for result in results
        ]
    
    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        score_threshold: float = DEFAULT_SCORE_THRESHOLD,
    ) -> RetrievalResult:
        """检索文档，并根据相似度决定是否拒答。"""

        results = self.search(
            query=query,
            top_k=top_k,
        )

        if not results:
            return RetrievalResult(
                query=query,
                refused=True,
                answer=(
                    "根据当前知识库无法回答该问题。"
                ),
                citations=[],
                results=[],
            )

        top_score = results[0]["score"]

        # 最高相似度低于阈值，说明没有可靠资料
        if top_score < score_threshold:
            return RetrievalResult(
                query=query,
                refused=True,
                answer=(
                    "根据当前知识库无法回答该问题。"
                ),
                citations=[],
                results=results,
            )

        citations = []

        for result in results:
            citations.append(
                {
                    "chunk_id": result["id"],
                    "source": result["source"],
                    "title": result["title"],
                    "heading": result["heading"],
                    "score": result["score"],
                }
            )

        # 现在还没有接入大模型生成
        # 暂时将最相关片段作为answer
        answer = results[0]["text"]

        return RetrievalResult(
            query=query,
            refused=False,
            answer=answer,
            citations=citations,
            results=results,
        )