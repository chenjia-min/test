from langgraph.graph import END, START, StateGraph

from app.agents.executors import (
    rag_executor,
    research_executor,
    text_to_sql_executor,
)
from app.agents.planning import planner_node
from app.agents.reflection import (
    fail_node,
    reflection_node,
    retry_node,
    route_after_reflection,
)
from app.agents.state import AgentState


def route_by_plan(state: AgentState) -> str:
    route = state.get("route")

    if route is None:
        return "research"

    return route


def build_agent_graph():
    builder = StateGraph(AgentState)

    builder.add_node("planner", planner_node)

    builder.add_node(
        "text_to_sql_executor",
        text_to_sql_executor,
    )
    builder.add_node(
        "rag_executor",
        rag_executor,
    )
    builder.add_node(
        "research_executor",
        research_executor,
    )

    builder.add_node(
        "reflection",
        reflection_node,
    )
    builder.add_node("retry", retry_node)
    builder.add_node("fail", fail_node)

    builder.add_edge(START, "planner")

    builder.add_conditional_edges(
        "planner",
        route_by_plan,
        {
            "text_to_sql": "text_to_sql_executor",
            "rag": "rag_executor",
            "research": "research_executor",
        },
    )

    builder.add_edge(
        "text_to_sql_executor",
        "reflection",
    )
    builder.add_edge(
        "rag_executor",
        "reflection",
    )
    builder.add_edge(
        "research_executor",
        "reflection",
    )

    builder.add_conditional_edges(
        "reflection",
        route_after_reflection,
        {
            "finish": END,
            "retry": "retry",
            "fail": "fail",
        },
    )

    builder.add_edge("retry", "planner")
    builder.add_edge("fail", END)

    return builder.compile()
