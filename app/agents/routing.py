from app.agents.state import AgentState, RouteName


def classify_route(message: str) -> RouteName:
    normalized = message.casefold()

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

    database_entities = (
        "员工",
        "部门",
        "工资",
        "薪资",
        "记录",
        "数据库",
        "数据表",
        "销售额",
        "订单数",
        "客户数",
        "各地区",
    )

    rag_keywords = (
        "文档",
        "规则",
        "制度",
        "定义",
        "说明",
        "口径",
        "退款",
        "售后",
        "积分",
        "会员",
        "优惠券",
        "gmv",
        "paid_at",
        "pay_amount",
        "refund_amount",
        "有效期",
        "发货",
        "到账",
        "取消订单",
        "自动确认收货",
    )

    has_query_action = any(
        keyword in normalized
        for keyword in query_actions
    )

    has_database_entity = any(
        keyword in normalized
        for keyword in database_entities
    )

    has_rag_keyword = any(
        keyword in normalized
        for keyword in rag_keywords
    )

    # 明确的统计查询优先进入Text-to-SQL
    if (
        "sql" in normalized
        or (
            has_query_action
            and has_database_entity
        )
    ):
        return "text_to_sql"

    # 业务规则、指标定义等进入RAG
    if has_rag_keyword:
        return "rag"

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
