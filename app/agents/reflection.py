import time

from app.agents.state import AgentState
from app.agents.tracing import make_trace_event

FAILURE_MARKERS = (
    "工具执行失败",
    "无法获取",
    "没有配置",
    "超过最大",
)


def reflection_node(state: AgentState) -> dict:
    started_at = time.perf_counter()

    answer = (state.get("answer") or "").strip()
    error = state.get("error")

    if error:
        passed = False
        feedback = f"执行出现错误：{error}"

    elif not answer:
        passed = False
        feedback = "执行结果为空，需要重新执行"

    elif len(answer) < 5:
        passed = False
        feedback = "回答过短，需要补充数据或解释"

    elif any(marker in answer for marker in FAILURE_MARKERS):
        passed = False
        feedback = "回答中包含失败信息，需要调整执行方式"

    else:
        passed = True
        feedback = "回答通过基础质量检查"

    return {
        "reflection_passed": passed,
        "reflection_feedback": feedback,
        "trace": [
            make_trace_event(
                node="reflection",
                message=feedback,
                step=state["step_count"],
                input_value={
                    "answer": answer,
                    "error": error,
                },
                output_value={
                    "passed": passed,
                    "feedback": feedback,
                },
                started_at=started_at,
                error=error,
            )
        ],
    }


def route_after_reflection(state: AgentState) -> str:
    """根据反思结果决定结束、重试或失败。"""
    if state.get("reflection_passed"):
        return "finish"

    retry_count = state.get("retry_count", 0)
    max_retries = state.get("max_retries", 2)
    step_count = state.get("step_count", 0)
    max_steps = state.get("max_steps", 10)

    if retry_count >= max_retries or step_count >= max_steps:
        return "fail"

    return "retry"


def retry_node(state: AgentState) -> dict:
    """清理上一次执行结果，并增加重试次数。"""
    started_at = time.perf_counter()
    next_retry_count = state.get("retry_count", 0) + 1
    feedback = state.get("reflection_feedback")

    return {
        "retry_count": next_retry_count,
        "answer": None,
        "error": None,
        "reflection_passed": None,
        "trace": [
            make_trace_event(
                node="retry",
                message=f"准备进行第 {next_retry_count} 次重试",
                step=state.get("step_count", 0),
                input_value={
                    "previous_error": state.get("error"),
                    "reflection_feedback": feedback,
                },
                output_value={
                    "retry_count": next_retry_count,
                    "feedback_preserved": feedback,
                },
                started_at=started_at,
            )
        ],
    }


def fail_node(state: AgentState) -> dict:
    """达到限制后生成最终失败结果。"""
    started_at = time.perf_counter()
    step_count = state.get("step_count", 0)
    max_steps = state.get("max_steps", 10)

    if step_count >= max_steps:
        error_code = "MAX_STEPS_EXCEEDED"
        message = f"执行失败：已达到最大步骤数 {max_steps}"
    else:
        max_retries = state.get("max_retries", 2)
        error_code = "MAX_RETRIES_EXCEEDED"
        message = f"执行失败：已达到最大重试次数 {max_retries}"

    return {
        "answer": message,
        "error": error_code,
        "reflection_passed": False,
        "trace": [
            make_trace_event(
                node="fail",
                message=message,
                step=step_count,
                input_value={
                    "step_count": step_count,
                    "max_steps": max_steps,
                    "retry_count": state.get("retry_count", 0),
                    "max_retries": state.get("max_retries", 2),
                    "reflection_feedback": state.get("reflection_feedback"),
                },
                output_value={
                    "error_code": error_code,
                    "answer": message,
                },
                started_at=started_at,
                error=error_code,
            )
        ],
    }
