import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.rag.chunker import load_knowledge

KNOWLEDGE_DIR = ROOT / "app" / "data" / "knowledge"

chunks = load_knowledge(
    KNOWLEDGE_DIR,
    max_chars=500,
    overlap=60,
)

print(f"总Chunk数量：{len(chunks)}")

for index, chunk in enumerate(chunks[:5], start=1):
    print("=" * 60)
    print(f"第{index}个Chunk")
    print(f"ID：{chunk.id}")
    print(f"来源：{chunk.source}")
    print(f"标题：{chunk.title}")
    print(f"章节：{chunk.heading}")
    print(f"正文：\n{chunk.text}")