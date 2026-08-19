import logging
import time

from app.agents.state import AgentState
from app.agents.tracing import make_trace_event
from app.services.tool_calling_service import (
    run_function_calling,
    run_text_generation,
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

RAG_SYSTEM_PROMPT = """
你是一个业务知识库问答助手。

必须遵守以下规则：
1. 只能依据用户消息中的参考资料回答。
2. 不得使用参考资料以外的知识。
3. 不得编造数字、制度、流程和来源。
4. 如果资料不足，回答“根据当前知识库无法回答该问题”。
5. 使用简洁、准确的中文回答。
6. 不需要自己编写来源，程序会自动追加来源。
""".strip()

# RAG执行节点
async def rag_executor(
    state: AgentState,
) -> dict:
    """执行RAG检索、拒答、生成和引用。"""

    started_at = time.perf_counter()
    execution_message = build_execution_message(state)

    # 重试时增加检索数量
    top_k = (
        5
        if state.get("reflection_feedback")
        else 3
    )

    result = dispatch_tool(
        tool_name="search_document",
        raw_arguments={
            "query": state["user_message"],
            "top_k": top_k,
        },
    )

    # 工具本身执行失败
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
                    message="RAG检索执行失败",
                    step=state["step_count"],
                    input_value={
                        "query": state["user_message"],
                        "top_k": top_k,
                    },
                    output_value=error,
                    started_at=started_at,
                    error=error_code,
                )
            ],
        }

    data = result["data"]

    # 检索结果不相关，直接拒答
    # 不再调用大模型，避免模型使用自身知识回答
    if data["refused"]:
        answer = data["answer"]

        return {
            "answer": answer,
            "error": None,
            "trace": [
                make_trace_event(
                    node="rag_executor",
                    message="知识库无相关资料，执行拒答",
                    step=state["step_count"],
                    input_value={
                        "query": state["user_message"],
                        "top_k": top_k,
                    },
                    output_value={
                        "refused": True,
                        "results": data["results"],
                    },
                    started_at=started_at,
                )
            ],
        }

    # 将Top-K片段拼成模型上下文
    context_blocks = []

    for index, item in enumerate(
        data["results"],
        start=1,
    ):
        context_blocks.append(
            "\n".join(
                [
                    f"[资料{index}]",
                    f"文件：{item['source']}",
                    f"章节：{item['heading']}",
                    f"内容：{item['text']}",
                ]
            )
        )

    context = "\n\n".join(context_blocks)

    generation_prompt = (
        f"参考资料：\n{context}\n\n"
        f"用户问题：\n{execution_message}"
    )

    try:
        generated_answer = await run_text_generation(
            system_prompt=RAG_SYSTEM_PROMPT,
            user_message=generation_prompt,
        )

    except Exception as exc:
        error_name = type(exc).__name__

        logger.exception("RAG answer generation failed")

        return {
            "answer": None,
            "error": error_name,
            "trace": [
                make_trace_event(
                    node="rag_executor",
                    message="RAG生成失败",
                    step=state["step_count"],
                    input_value={
                        "query": state["user_message"],
                        "result_count": len(
                            data["results"]
                        ),
                    },
                    output_value=None,
                    started_at=started_at,
                    error=error_name,
                )
            ],
        }

    # 来源由程序根据检索结果生成
    # 不让模型自己编造来源
    citation_lines = []

    for index, citation in enumerate(
        data["citations"],
        start=1,
    ):
        citation_lines.append(
            (
                f"[来源{index}] "
                f"{citation['source']} / "
                f"{citation['heading']} "
                f"(score={citation['score']:.4f})"
            )
        )

    citation_text = "\n".join(citation_lines)

    final_answer = (
        f"{generated_answer}\n\n"
        f"参考来源：\n{citation_text}"
    )

    return {
        "answer": final_answer,
        "error": None,
        "trace": [
            make_trace_event(
                node="rag_executor",
                message="RAG检索和生成成功",
                step=state["step_count"],
                input_value={
                    "query": state["user_message"],
                    "top_k": top_k,
                },
                output_value={
                    "answer": final_answer,
                    "citations": data["citations"],
                },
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
