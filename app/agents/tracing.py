import time
from typing import Any

from app.agents.state import TraceEvent


def summarize(
    value: Any,
    max_length: int = 300,
) -> str:
    text = str(value)

    if len(text) <= max_length:
        return text

    return text[:max_length] + "..."


def make_trace_event(
    *,
    node: str,
    message: str,
    step: int,
    input_value: Any,
    output_value: Any,
    started_at: float,
    error: str | None = None,
) -> TraceEvent:
    duration_ms = (
        time.perf_counter() - started_at
    ) * 1000

    return {
        "node": node,
        "message": message,
        "step": step,
        "input_summary": summarize(input_value),
        "output_summary": summarize(output_value),
        "duration_ms": round(duration_ms, 2),
        "error": error,
    }