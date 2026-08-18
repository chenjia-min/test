import asyncio

from app.services.chat_service import mock_llm_stream


async def main() -> None:
    async for chunk in mock_llm_stream("FastAPI是什么？"):
        print(chunk, end="", flush=True)

    print()


asyncio.run(main())