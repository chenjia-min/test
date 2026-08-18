"""Deterministic, dependency-free text embeddings suitable for local retrieval."""

from __future__ import annotations

import hashlib
import math
import re


class HashingEmbedder:
    def __init__(self, dimension: int = 512) -> None:
        if dimension < 32:
            raise ValueError("dimension must be at least 32")
        self.dimension = dimension

    @staticmethod
    def _tokens(text: str) -> list[str]:
        normalized = re.sub(r"\s+", "", text.casefold())
        chinese = [char for char in normalized if "\u4e00" <= char <= "\u9fff"]
        bigrams = [normalized[i : i + 2] for i in range(max(0, len(normalized) - 1))]
        words = re.findall(r"[a-z0-9_]+", text.casefold())
        return chinese + bigrams + words

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for token in self._tokens(text):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, "big")
            index = value % self.dimension
            vector[index] += -1.0 if value & 1 else 1.0
        norm = math.sqrt(sum(value * value for value in vector))
        return [value / norm for value in vector] if norm else vector

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        return [self.embed(text) for text in texts]
