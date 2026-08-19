import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.rag.service import RAGService

service = RAGService()

#query = "未发货订单申请退款需要多久审核？"
query = "paid_at字段表示下单时间还是支付时间？"

results = service.search(
    query=query,
    top_k=3,
)

print(f"问题：{query}")

for index, result in enumerate(results, start=1):
    print("=" * 60)
    print(f"Top {index}")
    print(f"相似度：{result['score']}")
    print(f"来源：{result['source']}")
    print(f"章节：{result['heading']}")
    print(f"内容：\n{result['text']}")

print("\n完整JSON：")

print(
    json.dumps(
        results,
        ensure_ascii=False,
        indent=2,
    )
)