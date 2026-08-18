from operator import add
from typing import Annotated, Literal, TypedDict

RouteName = Literal[
    "text_to_sql",
    "rag",
    "research",
]


class TraceEvent(TypedDict):
    node: str
    message: str
    step: int

    # 只记录摘要，不记录完整数据库结果或密钥
    input_summary: str
    output_summary: str

    duration_ms: float
    error: str | None


class PlanStep(TypedDict):
    action: str
    description: str


class AgentState(TypedDict):
    # 原始任务
    user_message: str

    # Planning
    route: RouteName | None
    plan: list[PlanStep]

    # ReAct执行结果
    answer: str | None
    error: str | None

    # Reflection
    reflection_passed: bool | None
    reflection_feedback: str | None
    retry_count: int
    max_retries: int

    # 执行控制
    step_count: int
    max_steps: int

    # 可观测性
    # 表示每个节点返回的新日志要追加到历史，而不是覆盖原有日志。
    trace: Annotated[list[TraceEvent], add]


# 增加统一的初始化函数
def create_initial_state(
    message: str,
    *,
    max_retries: int = 2,
    max_steps: int = 5,
) -> AgentState:
    return {
        "user_message": message,
        "route": None,
        "plan": [],
        "answer": None,
        "error": None,
        "reflection_passed": None,
        "reflection_feedback": None,
        "retry_count": 0,
        "max_retries": max_retries,
        "step_count": 0,
        "max_steps": max_steps,
        "trace": [],
    }
