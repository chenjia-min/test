import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.rag.service import RAGService

service = RAGService()

questions = [
    "未发货订单申请退款需要多久审核？",
    "GMV是否扣除退款金额？",
    "北京明天天气怎么样？",
    "如何治疗感冒？",
]

for question in questions:
    result = service.retrieve(
        query=question,
        top_k=3,
        score_threshold=0.62,
    )

    print("=" * 70)
    print(f"问题：{question}")
    print(f"是否拒答：{result.refused}")
    print(f"回答：{result.answer}")
    print("来源：")

    print(
        json.dumps(
            result.citations,
            ensure_ascii=False,
            indent=2,
        )
    )