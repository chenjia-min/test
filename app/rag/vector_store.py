"""基于NumPy的本地向量检索。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from app.rag.chunker import Chunk
from app.rag.embeddings import BGEEmbedder


@dataclass(frozen=True)
class SearchResult:
    """一条向量检索结果。"""

    chunk: Chunk
    score: float

    def to_dict(self) -> dict:
        return {
            **self.chunk.to_dict(),
            "score": round(self.score, 6),
        }


class VectorStore:
    """将Chunk和对应向量保存到本地。"""

    VERSION = 1

    def __init__(
        self,
        embedder: BGEEmbedder | None = None,
    ) -> None:
        self.embedder = embedder or BGEEmbedder()
        self._chunks: list[Chunk] = []

        self._vectors: NDArray[np.float32] = np.empty(
            shape=(0, 0),
            dtype=np.float32,
        )

    def build(
        self,
        chunks: list[Chunk],
    ) -> None:
        """为全部Chunk创建向量。"""

        if not chunks:
            raise ValueError("chunks不能为空")

        texts = [chunk.text for chunk in chunks]

        vectors = self.embedder.embed_documents(texts)

        self._chunks = chunks
        self._vectors = vectors

    def search(
        self,
        query: str,
        top_k: int = 3,
    ) -> list[SearchResult]:
        """检索相似度最高的Top-K个Chunk。"""

        if not query.strip():
            raise ValueError("query不能为空")

        if top_k < 1:
            raise ValueError("top_k必须大于0")

        if not self._chunks:
            raise ValueError("向量索引为空，请先构建索引")

        query_vector = self.embedder.embed_query(query)

        # 文档向量和查询向量都已经归一化
        # 点积等价于余弦相似度
        scores = self._vectors @ query_vector

        # 从高分到低分排列索引
        sorted_indices = np.argsort(scores)[::-1]

        results: list[SearchResult] = []

        for index in sorted_indices[:top_k]:
            results.append(
                SearchResult(
                    chunk=self._chunks[int(index)],
                    score=float(scores[int(index)]),
                )
            )

        return results

    def save(
        self,
        index_path: Path,
    ) -> None:
        """保存Chunk信息和向量。"""

        index_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        vector_path = index_path.with_suffix(".npy")

        payload = {
            "version": self.VERSION,
            "model_name": self.embedder.model_name,
            "chunks": [
                chunk.to_dict()
                for chunk in self._chunks
            ],
        }

        index_path.write_text(
            json.dumps(
                payload,
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        np.save(
            vector_path,
            self._vectors,
            allow_pickle=False,
        )

    @classmethod
    def load(
        cls,
        index_path: Path,
    ) -> VectorStore:
        """从本地读取Chunk和向量。"""

        payload = json.loads(
            index_path.read_text(encoding="utf-8")
        )

        if payload.get("version") != cls.VERSION:
            raise ValueError(
                "索引版本不匹配，请重新构建索引"
            )

        vector_path = index_path.with_suffix(".npy")

        if not vector_path.exists():
            raise FileNotFoundError(
                f"向量文件不存在：{vector_path}"
            )

        embedder = BGEEmbedder(
            model_name=payload["model_name"],
        )

        store = cls(embedder=embedder)

        store._chunks = [
            Chunk(**item)
            for item in payload["chunks"]
        ]

        store._vectors = np.load(
            vector_path,
            allow_pickle=False,
        ).astype(np.float32)

        return store