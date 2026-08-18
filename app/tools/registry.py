# 注册：记录系统有哪些工具
# 分发：根据模型返回的工具名，找到并执行对应函数

import json
import logging
from typing import Any

from pydantic import ValidationError

from app.schemas.tools import (
    ExecuteSqlArgs,
    GetSchemaArgs,
    SearchDocumentArgs,
)
from app.tools.execute_sql import (
    EXECUTE_SQL_TOOL,
    execute_sql,
)
from app.tools.get_schema import (
    GET_SCHEMA_TOOL,
    get_schema,
)
from app.tools.search_document import (
    SEARCH_DOCUMENT_TOOL,
    search_document,
)

logger = logging.getLogger(__name__)

TOOL_DEFINITIONS = [
    GET_SCHEMA_TOOL,
    EXECUTE_SQL_TOOL,
    SEARCH_DOCUMENT_TOOL,
]

TOOL_REGISTRY = {
    "get_schema": {
        "args_model": GetSchemaArgs,
        "handler": get_schema,
    },
    "execute_sql": {
        "args_model": ExecuteSqlArgs,
        "handler": execute_sql,
    },
    "search_document": {
        "args_model": SearchDocumentArgs,
        "handler": search_document,
    },
}


def dispatch_tool(
    tool_name: str,
    raw_arguments: str | dict[str, Any],
) -> dict[str, Any]:
    tool = TOOL_REGISTRY.get(tool_name)

    # 第一关：检查工具名
    if tool is None:
        return {
            "ok": False,
            "error": {
                "code": "UNKNOWN_TOOL",
                "message": f"未知工具：{tool_name}",
            },
        }

    # 第二关：把JSON字符串解析成字典
    if isinstance(raw_arguments, str):
        try:
            arguments = json.loads(raw_arguments)
        except json.JSONDecodeError as exc:
            return {
                "ok": False,
                "error": {
                    "code": "INVALID_JSON",
                    "message": f"工具参数不是合法JSON：{exc.msg}",
                },
            }
    else:
        arguments = raw_arguments

    # 第三关：必须是JSON对象，不能是列表、数字等
    if not isinstance(arguments, dict):
        return {
            "ok": False,
            "error": {
                "code": "INVALID_ARGUMENT_TYPE",
                "message": "工具参数必须是JSON对象",
            },
        }

    # 第四关：使用对应的Pydantic模型校验
    args_model = tool["args_model"]

    try:
        args = args_model.model_validate(arguments)
    except ValidationError as exc:
        return {
            "ok": False,
            "error": {
                "code": "INVALID_ARGUMENTS",
                "message": "工具参数校验失败",
                "details": exc.errors(
                    include_url=False,
                    include_input=False,
                ),
            },
        }

    # 第五关：调用真正的本地工具
    handler = tool["handler"]

    try:
        return handler(args)
    except Exception:
        logger.exception(
            "tool execution failed: %s",
            tool_name,
        )

        return {
            "ok": False,
            "error": {
                "code": "TOOL_EXECUTION_ERROR",
                "message": f"工具执行失败：{tool_name}",
            },
        }


if __name__ == "__main__":
    test_cases = [
        {
            "tool_name": "get_schema",
            "arguments": {},
        },
        {
            "tool_name": "execute_sql",
            "arguments": {
                "sql": "SELECT * FROM employees LIMIT 3",
            },
        },
        {
            "tool_name": "search_document",
            "arguments": {
                "query": "未发货订单退款审核时间",
                "top_k": 2,
            },
        },
    ]

    for test_case in test_cases:
        result = dispatch_tool(
            tool_name=test_case["tool_name"],
            raw_arguments=test_case["arguments"],
        )

        print(f"\n工具：{test_case['tool_name']}")
        print(
            json.dumps(
                result,
                ensure_ascii=False,
                indent=2,
            )
        )
