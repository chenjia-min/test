import asyncio
from collections.abc import AsyncIterator


async def mock_llm_stream(message: str) -> AsyncIterator[str]:
    response = f"收到你的问题：{message}。这是第一天的模拟流式响应。"

    for character in response:
        await asyncio.sleep(0.05)
        yield character
