import logging
import time

from app.agents.state import AgentState
from app.agents.tracing import make_trace_event
from app.services.tool_calling_service import (
    run_function_calling,
)
from app.tools.registry import dispatch_tool

logger = logging.getLogger(__name__)


# Text-to-SQL执行节点
async def text_to_sql_executor(
    state: AgentState,
) -> dict:
    started_at = time.perf_counter()
    execution_message = build_execution_message(state)
    try:
        execution_message = build_execution_message(state)

        answer = await run_function_calling(execution_message)

        return {
            "answer": answer,
            "error": None,
            "trace": [
                make_trace_event(
                    node="text_to_sql_executor",
                    message="Text-to-SQL执行成功",
                    step=state["step_count"],
                    input_value=execution_message,
                    output_value=answer,
                    started_at=started_at,
                )
            ],
        }

    except Exception as exc:
        error_name = type(exc).__name__
        logger.exception("text-to-sql executor failed")

        return {
            "answer": None,
            "error": type(exc).__name__,
            "trace": [
                make_trace_event(
                    node="text_to_sql_executor",
                    message="Text-to-SQL执行失败",
                    step=state["step_count"],
                    input_value=execution_message,
                    output_value=None,
                    started_at=started_at,
                    error=error_name,
                )
            ],
        }


# 执行链路
# LangGraph进入text_to_sql_executor
# → run_function_calling
# → 模型选择get_schema/execute_sql
# → dispatch_tool
# → 工具结果返回模型
# → 得到最终答案
# → 写回AgentState


# RAG执行节点
async def rag_executor(
    state: AgentState,
) -> dict:
    started_at = time.perf_counter()
    execution_message = build_execution_message(state)
    top_k = 5 if state.get("reflection_feedback") else 3

    result = dispatch_tool(
        tool_name="search_document",
        raw_arguments={
            "query": state["user_message"],
            "top_k": top_k,
        },
    )

    if not result.get("ok"):
        error = result.get(
            "error",
            {
                "code": "UNKNOWN_ERROR",
                "message": "文档搜索失败",
            },
        )
        error_code = error["code"]

        return {
            "answer": None,
            "error": error_code,
            "trace": [
                make_trace_event(
                    node="rag_executor",
                    message="文档检索失败",
                    step=state["step_count"],
                    input_value={
                        "query": state["user_message"],
                        "top_k": top_k,
                        "retry_feedback": state.get("reflection_feedback"),
                    },
                    output_value=error,
                    started_at=started_at,
                    error=error_code,
                )
            ],
        }

    data = result["data"]

    return {
        "answer": str(data),
        "error": None,
        "trace": [
            make_trace_event(
                node="rag_executor",
                message="文档检索成功",
                step=state["step_count"],
                input_value={
                    "query": execution_message,
                    "top_k": top_k,
                },
                output_value=data,
                started_at=started_at,
            )
        ],
    }


# Research执行节点
async def research_executor(
    state: AgentState,
) -> dict:
    started_at = time.perf_counter()
    execution_message = build_execution_message(state)
    prompt = (
        "请分析下面的综合问题。"
        "如果需要查询本地数据库或文档，"
        "请调用相应工具。"
        "如果现有材料不足，必须明确说明。\n\n"
        f"{execution_message}"
    )

    try:
        answer = await run_function_calling(prompt)

        return {
            "answer": answer,
            "error": None,
            "trace": [
                make_trace_event(
                    node="research_executor",
                    message="综合研究执行成功",
                    step=state["step_count"],
                    input_value=prompt,
                    output_value=answer,
                    started_at=started_at,
                )
            ],
        }

    except Exception as exc:
        error_name = type(exc).__name__
        logger.exception("research executor failed")

        return {
            "answer": None,
            "error": error_name,
            "trace": [
                make_trace_event(
                    node="research_executor",
                    message="综合研究执行失败",
                    step=state["step_count"],
                    input_value=prompt,
                    output_value=None,
                    started_at=started_at,
                    error=error_name,
                )
            ],
        }


def build_execution_message(
    state: AgentState,
) -> str:
    user_message = state["user_message"]
    feedback = state.get("reflection_feedback")

    if not feedback:
        return user_message

    return (
        f"原始问题：{user_message}\n\n"
        f"上一次执行没有通过检查，原因：{feedback}\n"
        "请根据反馈调整执行方式，不要机械重复上一次结果。"
    )
