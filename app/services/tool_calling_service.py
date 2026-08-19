import asyncio
import json
from typing import Any

from openai import AsyncOpenAI, RateLimitError

from app.core.config import get_settings
from app.tools.registry import (
    TOOL_DEFINITIONS,
    dispatch_tool,
)

SYSTEM_PROMPT = """
你是一个本地数据分析助手。

你可以使用三个本地工具：
1. get_schema：查询本地数据库结构。
2. execute_sql：执行只读SQL。
3. search_document：搜索本地文档。

必须遵守以下规则：
- 需要查询数据库时，先使用get_schema确认表和字段。
- 只能执行只读SQL。
- 不得编造数据库内容或工具结果。
- 工具执行失败时，根据错误调整调用或向用户说明。
- 获得工具结果后，使用中文回答用户。
""".strip()


def create_model_client() -> AsyncOpenAI:
    settings = get_settings()

    if not settings.model_api_key:
        raise RuntimeError("没有配置MODEL_API_KEY")

    if not settings.model_base_url:
        raise RuntimeError("没有配置MODEL_BASE_URL")

    if not settings.model_name:
        raise RuntimeError("没有配置MODEL_NAME")

    return AsyncOpenAI(
        api_key=settings.model_api_key,
        base_url=settings.model_base_url,
        timeout=settings.model_timeout_seconds,
    )

async def run_text_generation(
    system_prompt: str,
    user_message: str,
) -> str:
    """不调用工具，只进行一次文本生成。"""

    settings = get_settings()
    client = create_model_client()

    response = await client.chat.completions.create(
        model=settings.model_name,
        messages=[
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": user_message,
            },
        ],
        temperature=0,
    )

    content = response.choices[0].message.content

    if not content:
        raise RuntimeError("模型没有返回文本内容")

    return content.strip()

#run_function_calling()：模型可以自主选择工具。
#run_text_generation()：没有传入 tools，只能根据已检索资料生成文字。


async def run_function_calling(
    user_message: str,
) -> str:
    settings = get_settings()
    client = create_model_client()

    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": user_message,
        },
    ]

    for round_number in range(
        1,
        settings.max_tool_rounds + 1,
    ):
        print(f"\n===== 第 {round_number} 轮模型请求 =====")

        retry_wait_seconds = [5, 15, 30]

        for attempt in range(len(retry_wait_seconds) + 1):
            try:
                response = await client.chat.completions.create(  # thought决策
                    model=settings.model_name,
                    messages=messages,
                    tools=TOOL_DEFINITIONS,
                    tool_choice="auto",
                    temperature=0,
                )
                break

            except RateLimitError:
                if attempt >= len(retry_wait_seconds):
                    raise RuntimeError("ModelScope连续限流，请稍后重新运行")

                wait_seconds = retry_wait_seconds[attempt]

                print(
                    f"ModelScope触发限流，{wait_seconds}秒后进行第{attempt + 1}次重试"
                )

                await asyncio.sleep(wait_seconds)

        assistant_message = response.choices[0].message

        # 把模型消息加入对话历史。
        # 如果里面包含tool_calls，也必须完整保留。
        messages.append(
            assistant_message.model_dump(
                exclude_none=True,
            )
        )

        tool_calls = assistant_message.tool_calls  # Action

        # 没有工具调用，说明模型给出了最终回答。
        if not tool_calls:
            if assistant_message.content:
                return assistant_message.content

            raise RuntimeError("模型既没有返回文本，也没有返回工具调用")

        # 一轮模型回复可能包含一个或多个工具调用。
        for tool_call in tool_calls:
            tool_name = tool_call.function.name
            raw_arguments = tool_call.function.arguments  # 工具参数

            print(f"工具名称：{tool_name}")
            print(f"原始参数：{raw_arguments}")

            # registry负责参数校验和本地工具执行。
            tool_result = (
                dispatch_tool(  # dispatch_tool()执行动作 tool_result Observation
                    tool_name=tool_name,
                    raw_arguments=raw_arguments,
                )
            )

            print("工具执行结果：")
            print(
                json.dumps(
                    tool_result,
                    ensure_ascii=False,
                    indent=2,
                    default=str,
                )
            )

            # 将工具执行结果追加到对话，再发给模型。 写回观察
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(
                        tool_result,
                        ensure_ascii=False,
                        default=str,
                    ),
                }
            )

    raise RuntimeError(
        f"超过最大工具调用轮数：{settings.max_tool_rounds}"  # 安全阀
    )


async def main() -> None:
    question = input("请输入问题：").strip()

    if not question:
        print("问题不能为空")
        return

    answer = await run_function_calling(question)

    print("\n===== 最终回答 =====")
    print(answer)  # final answer


if __name__ == "__main__":
    asyncio.run(main())
