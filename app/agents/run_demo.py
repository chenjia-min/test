import asyncio
import json

from app.agents.graph import build_agent_graph
from app.agents.state import create_initial_state


async def main() -> None:
    graph = build_agent_graph()

    state = create_initial_state(
        "安全部门有多少名员工？",
        max_retries=2,
        max_steps=5,
    )

    result = await graph.ainvoke(
        state,
        config={
            "recursion_limit": 20,
        },
    )

    print("\n===== 路由 =====")
    print(result["route"])

    print("\n===== 最终回答 =====")
    print(result["answer"])

    print("\n===== 完整执行轨迹 =====")
    print(
        json.dumps(
            result["trace"],
            ensure_ascii=False,
            indent=2,
            default=str,
        )
    )


if __name__ == "__main__":
    asyncio.run(main())