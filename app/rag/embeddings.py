"""使用BGE模型生成文本向量。"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from sentence_transformers import SentenceTransformer


class BGEEmbedder:
    """中文文本向量模型。"""

    QUERY_INSTRUCTION = (
        "为这个句子生成表示以用于检索相关文章："
    )

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-zh-v1.5",
        device: str = "cpu",
    ) -> None:
        self.model_name = model_name

        self.model = SentenceTransformer(
            model_name,
            device=device,
        )

    def embed_documents(
        self,
        texts: list[str],
    ) -> NDArray[np.float32]:
        """对文档片段进行向量化。"""

        if not texts:
            return np.empty(
                shape=(0, 0),
                dtype=np.float32,
            )

        vectors = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=True,
        )

        return np.asarray(
            vectors,
            dtype=np.float32,
        )

    def embed_query(
        self,
        query: str,
    ) -> NDArray[np.float32]:
        """对用户问题进行向量化。"""

        if not query.strip():
            raise ValueError("query不能为空")

        query_with_instruction = (
            self.QUERY_INSTRUCTION + query.strip()
        )

        vector = self.model.encode(
            query_with_instruction,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        return np.asarray(
            vector,
            dtype=np.float32,
        )