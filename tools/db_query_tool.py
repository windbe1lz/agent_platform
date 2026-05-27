"""
tools/db_query_tool.py
数据库查询工具 —— Agent 可执行只读 SQL 查询。
"""
from __future__ import annotations

import logging
from typing import Any

from tools.base import BaseTool, ToolResult

logger = logging.getLogger(__name__)


class DBQueryTool(BaseTool):
    name = "db_query"
    description = "查询数据库中的数据。支持 SQL 查询，仅允许 SELECT 语句（只读）。"
    parameters = {
        "type": "object",
        "properties": {
            "sql": {
                "type": "string",
                "description": "只读 SQL 查询语句（仅 SELECT）",
            },
            "limit": {
                "type": "integer",
                "description": "返回行数上限，默认 100",
                "default": 100,
            },
        },
        "required": ["sql"],
    }

    def __init__(self, connection_string: str | None = None):
        self._conn_string = connection_string

    async def run(self, sql: str = "", limit: int = 100, **kwargs) -> ToolResult:
        # 安全检查：只允许 SELECT
        normalized = sql.strip().upper()
        if not normalized.startswith("SELECT"):
            return ToolResult(
                success=False,
                error="仅允许 SELECT 查询，禁止写入操作",
            )

        # 强制追加 LIMIT
        if "LIMIT" not in normalized:
            sql = f"{sql.rstrip(';')} LIMIT {limit}"

        logger.info(f"[DBQueryTool] 执行查询: {sql[:100]}...")

        try:
            import sqlalchemy as sa
            from config.settings import settings

            conn_str = self._conn_string or settings.mysql_uri
            if not conn_str:
                return ToolResult(
                    success=False,
                    error="数据库未配置，请设置 MYSQL_URI",
                )

            engine = sa.create_engine(conn_str)
            with engine.connect() as conn:
                result = conn.execute(sa.text(sql))
                rows = [dict(row._mapping) for row in result]

            return ToolResult(
                success=True,
                data=rows,
                metadata={"row_count": len(rows), "limit": limit},
            )
        except ImportError:
            return ToolResult(success=False, error="SQLAlchemy 未安装")
        except Exception as e:
            return ToolResult(success=False, error=str(e))
