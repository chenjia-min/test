from app.agents.state import AgentState, RouteName


def classify_route(message: str) -> RouteName:
    normalized = message.lower()

    document_keywords = (
        "文档",
        "定义",
        "制度",
        "说明",
        "口径",
    )

    database_entities = (
        "员工",
        "部门",
        "工资",
        "薪资",
        "安全事件",
        "记录",
        "数据库",
        "数据表",
        "字段",
        "销售额",
        "订单",
        "客户",
        "地区",
    )

    query_actions = (
        "多少",
        "数量",
        "人数",
        "统计",
        "平均",
        "总数",
        "最高",
        "最低",
        "查询",
        "列出",
    )

    if any(
        keyword in normalized
        for keyword in document_keywords
    ):
        return "rag"

    has_database_entity = any(
        keyword in normalized
        for keyword in database_entities
    )
    has_query_action = any(
        keyword in normalized
        for keyword in query_actions
    )

    if (
        "sql" in normalized
        or has_database_entity
        and has_query_action
    ):
        return "text_to_sql"

    return "research"

def route_node(state: AgentState) -> dict:
    next_step = state["step_count"] + 1
    route = classify_route(state["user_message"])

    return {
        "route": route,
        "step_count": next_step,
        "error": None,
        "trace": [
            {
                "node": "route",
                "message": f"route={route}",
                "step": next_step,
            }
        ],
    }
