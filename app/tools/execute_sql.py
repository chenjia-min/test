import json
import sqlite3
import time
from pathlib import Path
from typing import Any

from app.schemas.tools import ExecuteSqlArgs

DB_PATH = Path(__file__).parent.parent / "data/demo.db"
MAX_RETURN_ROWS = 100
QUERY_TIMEOUT_SECONDS = 2.0


EXECUTE_SQL_TOOL = {
    "type": "function",
    "function": {
        "name": "execute_sql",
        "description": (
            "执行一条只读的 SQLite SELECT 查询，并返回字段名和查询结果。"
            "禁止执行 INSERT、UPDATE、DELETE、DROP 等修改数据库的操作。"
        ),
        "parameters": ExecuteSqlArgs.model_json_schema(),
    },
}


# sql安全校验
def validate_readonly_sql(sql: str) -> str:
    normalized_sql = sql.strip()

    # 允许末尾有一个分号
    if normalized_sql.endswith(";"):
        normalized_sql = normalized_sql[:-1].strip()

    if not normalized_sql:
        raise ValueError("SQL不能为空")

    # 第一版只允许 SELECT，便于控制安全边界
    if not normalized_sql.lower().startswith("select"):
        raise ValueError("只允许执行SELECT查询")

    # 防止一次提交多条SQL
    if ";" in normalized_sql:
        raise ValueError("一次只能执行一条SQL")

    return normalized_sql


# 执行sql
def execute_sql(args: ExecuteSqlArgs) -> dict[str, Any]:
    if not DB_PATH.exists():
        return {
            "ok": False,
            "error": {
                "code": "DATABASE_NOT_FOUND",
                "message": f"数据库不存在：{DB_PATH}",
            },
        }

    try:
        sql = validate_readonly_sql(args.sql)
    except ValueError as exc:
        return {
            "ok": False,
            "error": {
                "code": "UNSAFE_SQL",
                "message": str(exc),
            },
        }

    try:
        # 以只读方式打开数据库，形成第二层保护
        database_uri = f"{DB_PATH.resolve().as_uri()}?mode=ro"

        with sqlite3.connect(
            database_uri,
            uri=True,
        ) as connection:
            connection.row_factory = sqlite3.Row

            # 超过指定时间后，中断查询
            deadline = time.monotonic() + QUERY_TIMEOUT_SECONDS

            def check_timeout() -> int:
                if time.monotonic() > deadline:
                    return 1
                return 0

            connection.set_progress_handler(check_timeout, 1000)

            cursor = connection.execute(sql)

            columns = [item[0] for item in cursor.description or []]

            # 多读取一行，用来判断结果是否被截断
            rows = cursor.fetchmany(MAX_RETURN_ROWS + 1)
            truncated = len(rows) > MAX_RETURN_ROWS
            rows = rows[:MAX_RETURN_ROWS]

            data = [dict(row) for row in rows]

    except sqlite3.OperationalError as exc:
        message = str(exc)

        if "interrupted" in message.lower():
            code = "QUERY_TIMEOUT"
            message = "SQL查询超时"
        else:
            code = "SQL_EXECUTION_ERROR"

        return {
            "ok": False,
            "error": {
                "code": code,
                "message": message,
            },
        }

    except sqlite3.Error as exc:
        return {
            "ok": False,
            "error": {
                "code": "DATABASE_ERROR",
                "message": str(exc),
            },
        }

    return {
        "ok": True,
        "data": {
            "columns": columns,
            "rows": data,
            "row_count": len(data),
            "truncated": truncated,
        },
    }


if __name__ == "__main__":
    raw_arguments = {
        "sql": "SELECT * FROM employees LIMIT 5",
    }

    args = ExecuteSqlArgs.model_validate(raw_arguments)
    result = execute_sql(args)

    print(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
        )
    )
