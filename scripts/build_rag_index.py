"""Build the local business knowledge vector index."""
# ruff: noqa: I001

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.rag.service import RAGService


if __name__ == "__main__":
    service = RAGService()
    count = service.build_index()
    print(f"RAG index built: {count} chunks -> {service.index_path}")
