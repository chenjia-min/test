import asyncio
import json
import logging
from collections.abc import AsyncIterator

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from app.core.config import get_settings
from app.schemas.chat import ChatRequest, HealthResponse
from app.services.chat_service import mock_llm_stream

router = APIRouter()
logger = logging.getLogger(__name__)


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(status="ok")


@router.post("/chat")
async def chat(request: ChatRequest) -> StreamingResponse:
    settings = get_settings()

    async def generate() -> AsyncIterator[str]:
        logger.info("chat request received")

        try:
            async with asyncio.timeout(settings.model_timeout_seconds):
                async for chunk in mock_llm_stream(request.message):
                    # 字符转换为json
                    payload = json.dumps(
                        {
                            "type": "chunk",
                            "content": chunk,
                        },
                        ensure_ascii=False,
                    )

                    yield f"data: {payload}\n\n"

            done = json.dumps(
                {
                    "type": "done",
                },
                ensure_ascii=False,
            )

            yield f"data: {done}\n\n"

        except TimeoutError:
            logger.warning("chat request timed out")

            error = json.dumps(
                {
                    "type": "error",
                    "message": "模型响应超时",
                },
                ensure_ascii=False,
            )

            yield f"data: {error}\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
    )
