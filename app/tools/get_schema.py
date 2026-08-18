import json
import sqlite3
from pathlib import Path
from typing import Any

from app.schemas.tools import GetSchemaArgs

DB_PATH = Path(__file__).parent.parent / "data/demo.db"


# 1. 给大模型看的工具说明书
GET_SCHEMA_TOOL = {
    "type": "function",
    "function": {
        "name": "get_schema",
        "description": "查询本地数据库的表结构和字段信息",
        "parameters": GetSchemaArgs.model_json_schema(),
    },
}


# 2. 真正执行任务的 Python 函数
def get_schema(args: GetSchemaArgs) -> dict[str, Any]:
    if not DB_PATH.exists():
        return {
            "ok": False,
            "error": {
                "code": "DATABASE_NOT_FOUND",
                "message": f"数据库不存在：{DB_PATH}",
            },
        }

    with sqlite3.connect(DB_PATH) as connection:
        connection.row_factory = sqlite3.Row

        rows = connection.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
              AND name NOT LIKE 'sqlite_%'
            ORDER BY name
            """
        ).fetchall()

        all_table_names = [row["name"] for row in rows]

        if args.table_name is None:
            target_tables = all_table_names
        elif args.table_name in all_table_names:
            target_tables = [args.table_name]
        else:
            return {
                "ok": False,
                "error": {
                    "code": "TABLE_NOT_FOUND",
                    "message": f"数据表不存在：{args.table_name}",
                },
            }

        tables = []

        for table_name in target_tables:
            # table_name 已经和数据库中的真实表名核对过
            safe_name = table_name.replace('"', '""')

            column_rows = connection.execute(
                f'PRAGMA table_info("{safe_name}")'
            ).fetchall()

            columns = [
                {
                    "name": row["name"],
                    "type": row["type"],
                    "nullable": not bool(row["notnull"]),
                    "default": row["dflt_value"],
                    "primary_key": bool(row["pk"]),
                }
                for row in column_rows
            ]

            tables.append(
                {
                    "name": table_name,
                    "columns": columns,
                }
            )

    return {
        "ok": True,
        "data": {
            "table_count": len(tables),
            "tables": tables,
        },
    }


# 3.仅用于现在手动测试
if __name__ == "__main__":
    # 假装这是模型返回的参数
    raw_arguments = {
        "table_name": "employees",
    }

    # 第一步：校验参数
    args = GetSchemaArgs.model_validate(raw_arguments)
    print("校验后的参数：")
    print(args)

    # 第二步：执行工具
    result = get_schema(args)
    print("工具执行结果：")
    print(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
        )
    )
