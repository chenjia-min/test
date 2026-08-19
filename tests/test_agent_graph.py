import pytest

from app.agents import executors
from app.agents.graph import build_agent_graph
from app.agents.state import create_initial_state


# Text-to-SQL路由测试
@pytest.mark.asyncio
async def test_text_to_sql_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_function_calling(
        message: str,
    ) -> str:
        return "华北地区销售额为100万元。"

    monkeypatch.setattr(
        executors,
        "run_function_calling",
        fake_function_calling,
    )

    graph = build_agent_graph()

    result = await graph.ainvoke(create_initial_state("统计各地区销售额"))

    assert result["route"] == "text_to_sql"
    assert result["answer"] == "华北地区销售额为100万元。"
    assert result["reflection_passed"] is True
    assert result["error"] is None


# 检查执行轨迹
@pytest.mark.asyncio
async def test_trace_contains_full_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_function_calling(
        message: str,
    ) -> str:
        return "数据库查询执行成功，结果共有10条记录。"

    monkeypatch.setattr(
        executors,
        "run_function_calling",
        fake_function_calling,
    )

    graph = build_agent_graph()

    result = await graph.ainvoke(create_initial_state("数据库中有多少条销售记录"))

    node_names = [event["node"] for event in result["trace"]]

    assert node_names == [
        "planner",
        "text_to_sql_executor",
        "reflection",
    ]

    for event in result["trace"]:
        assert "node" in event
        assert "message" in event
        assert "step" in event
        assert "input_summary" in event
        assert "output_summary" in event
        assert "duration_ms" in event
        assert "error" in event
        assert event["duration_ms"] >= 0


@pytest.mark.asyncio
async def test_rag_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_dispatch_tool(
        tool_name: str,
        raw_arguments: dict,
    ) -> dict:
        assert tool_name == "search_document"

        return {
            "ok": True,
            "data": {
                "query": raw_arguments["query"],
                "refused": False,
                "answer": "原始检索片段",
                "citations": [
                    {
                        "chunk_id": "chunk-001",
                        "source": (
                            "sales_data_dictionary.md"
                        ),
                        "title": "销售数据字典",
                        "heading": "GMV与净销售额",
                        "score": 0.88,
                    }
                ],
                "results": [
                    {
                        "id": "chunk-001",
                        "source": (
                            "sales_data_dictionary.md"
                        ),
                        "title": "销售数据字典",
                        "heading": "GMV与净销售额",
                        "text": (
                            "GMV通常不扣退款且不含运费。"
                        ),
                        "score": 0.88,
                    }
                ],
            },
        }

    async def fake_text_generation(
        system_prompt: str,
        user_message: str,
    ) -> str:
        assert "参考资料" in user_message
        assert "GMV" in user_message

        return "GMV通常不扣除退款金额，且不包含运费。"

    monkeypatch.setattr(
        executors,
        "dispatch_tool",
        fake_dispatch_tool,
    )

    monkeypatch.setattr(
        executors,
        "run_text_generation",
        fake_text_generation,
    )

    graph = build_agent_graph()

    result = await graph.ainvoke(
        create_initial_state(
            "文档中GMV的定义是什么"
        )
    )

    assert result["route"] == "rag"
    assert "不扣除退款" in result["answer"]
    assert "sales_data_dictionary.md" in result["answer"]
    assert result["reflection_passed"] is True
    assert result["error"] is None

# research路由测试
@pytest.mark.asyncio
async def test_research_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_function_calling(
        message: str,
    ) -> str:
        return "人工智能将从效率、决策和产品创新三个方面影响企业经营。"

    monkeypatch.setattr(
        executors,
        "run_function_calling",
        fake_function_calling,
    )

    graph = build_agent_graph()

    result = await graph.ainvoke(create_initial_state("分析人工智能对企业经营的影响"))

    assert result["route"] == "research"
    assert result["reflection_passed"] is True


# 测试Reflection重试和终止
@pytest.mark.asyncio
async def test_empty_answer_retries_and_stops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_empty_answer(
        message: str,
    ) -> str:
        return ""

    monkeypatch.setattr(
        executors,
        "run_function_calling",
        fake_empty_answer,
    )

    graph = build_agent_graph()

    result = await graph.ainvoke(
        create_initial_state(
            "分析人工智能发展趋势",
            max_retries=2,
            max_steps=5,
        )
    )

    assert result["reflection_passed"] is False
    assert result["retry_count"] == 2
    assert result["error"] == "MAX_RETRIES_EXCEEDED"

    node_names = [event["node"] for event in result["trace"]]

    assert "retry" in node_names
    assert "fail" in node_names


@pytest.mark.asyncio
async def test_retry_uses_reflection_feedback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    received_messages: list[str] = []

    async def fake_function_calling(
        message: str,
    ) -> str:
        received_messages.append(message)

        if len(received_messages) == 1:
            return ""

        return "根据反馈重新执行后，查询结果共有2条记录。"

    monkeypatch.setattr(
        executors,
        "run_function_calling",
        fake_function_calling,
    )

    graph = build_agent_graph()

    result = await graph.ainvoke(
        create_initial_state(
            "数据库中有多少条记录",
            max_retries=2,
            max_steps=5,
        )
    )

    assert len(received_messages) == 2
    assert "上一次执行没有通过检查" in received_messages[1]
    assert "执行结果为空" in received_messages[1]
    assert result["reflection_passed"] is True
    assert result["retry_count"] == 1

#拒答测试
@pytest.mark.asyncio
async def test_rag_refuses_unrelated_question(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_called = False

    def fake_dispatch_tool(
        tool_name: str,
        raw_arguments: dict,
    ) -> dict:
        return {
            "ok": True,
            "data": {
                "query": raw_arguments["query"],
                "refused": True,
                "answer": (
                    "根据当前知识库无法回答该问题。"
                ),
                "citations": [],
                "results": [],
            },
        }

    async def fake_text_generation(
        system_prompt: str,
        user_message: str,
    ) -> str:
        nonlocal model_called
        model_called = True
        return "不应该生成该回答"

    monkeypatch.setattr(
        executors,
        "dispatch_tool",
        fake_dispatch_tool,
    )

    monkeypatch.setattr(
        executors,
        "run_text_generation",
        fake_text_generation,
    )

    graph = build_agent_graph()

    result = await graph.ainvoke(
        create_initial_state(
            "文档中北京明天天气怎么样"
        )
    )

    assert result["route"] == "rag"
    assert result["answer"] == (
        "根据当前知识库无法回答该问题。"
    )
    assert model_called is False
    assert result["reflection_passed"] is True