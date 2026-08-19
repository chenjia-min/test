import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.agents.graph import build_agent_graph
from app.agents.state import create_initial_state


async def main() -> None:
    graph = build_agent_graph()

    questions = [
        "未发货订单申请退款需要多久审核？",
        "GMV是否扣除退款金额和运费？",
        "文档中北京明天天气怎么样？",
    ]

    for question in questions:
        result = await graph.ainvoke(
            create_initial_state(question)
        )

        print("=" * 70)
        print(f"问题：{question}")
        print(f"路由：{result['route']}")
        print(f"回答：\n{result['answer']}")
        print(
            f"反思是否通过："
            f"{result['reflection_passed']}"
        )

        print("执行轨迹：")

        for event in result["trace"]:
            print(
                f"- {event['node']}: "
                f"{event['message']}"
            )


if __name__ == "__main__":
    asyncio.run(main())