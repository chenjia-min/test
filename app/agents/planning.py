import time

from app.agents.routing import classify_route
from app.agents.state import AgentState, PlanStep, RouteName
from app.agents.tracing import make_trace_event


def build_plan(route: RouteName) -> list[PlanStep]:
    plans: dict[RouteName, list[PlanStep]] = {
        "text_to_sql": [
            {
                "action": "get_schema",
                "description": "查询相关数据库表和字段",
            },
            {
                "action": "execute_sql",
                "description": "生成并执行只读SQL",
            },
            {
                "action": "generate_answer",
                "description": "根据查询结果生成回答",
            },
        ],
        "rag": [
            {
                "action": "search_document",
                "description": "搜索相关业务文档",
            },
            {
                "action": "generate_answer",
                "description": "根据文档内容生成回答",
            },
        ],
        "research": [
            {
                "action": "analyze_question",
                "description": "拆解综合问题",
            },
            {
                "action": "use_available_tools",
                "description": "根据需要使用数据库或文档工具",
            },
            {
                "action": "generate_answer",
                "description": "汇总结果并生成回答",
            },
        ],
    }

    return plans[route]


def planner_node(state: AgentState) -> dict:
    started_at = time.perf_counter()

    route = classify_route(state["user_message"])
    plan = build_plan(route)
    next_step = state["step_count"] + 1

    return {
        "route": route,
        "plan": plan,
        "step_count": next_step,
        "reflection_passed": None,
        "trace": [
            make_trace_event(
                node="planner",
                message="生成任务计划并选择执行路由",
                step=next_step,
                input_value={
                    "user_message": state["user_message"],
                    "previous_feedback": state.get(
                        "reflection_feedback"
                    ),
                },
                output_value={
                    "route": route,
                    "plan": plan,
                },
                started_at=started_at,
            )
        ],
    }
