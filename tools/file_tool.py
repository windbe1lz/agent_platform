"""
tools/file_tool.py
文件操作工具 —— Agent 可读写临时文件（受限于沙箱目录）。
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

from tools.base import BaseTool, ToolResult

logger = logging.getLogger(__name__)


class FileTool(BaseTool):
    name = "file_operations"
    description = "在沙箱目录中读写文件。用于保存中间结果、生成临时文件等。"
    parameters = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["read", "write", "list", "delete"],
                "description": "操作类型：read/write/list/delete",
            },
            "path": {
                "type": "string",
                "description": "沙箱内的相对文件路径",
            },
            "content": {
                "type": "string",
                "description": "写入内容（action=write 时必填）",
            },
        },
        "required": ["action", "path"],
    }

    def __init__(self, sandbox_dir: str | None = None):
        self._sandbox_dir = Path(sandbox_dir or tempfile.gettempdir()) / "agent_sandbox"
        self._sandbox_dir.mkdir(parents=True, exist_ok=True)

    async def run(
        self,
        action: str = "",
        path: str = "",
        content: str = "",
        **kwargs,
    ) -> ToolResult:
        full_path = (self._sandbox_dir / path).resolve()

        # 禁止路径穿越
        if not str(full_path).startswith(str(self._sandbox_dir.resolve())):
            return ToolResult(success=False, error="禁止访问沙箱外文件")

        try:
            if action == "read":
                if not full_path.exists():
                    return ToolResult(success=False, error=f"文件不存在: {path}")
                text = full_path.read_text(encoding="utf-8")
                return ToolResult(success=True, data=text)

            elif action == "write":
                full_path.parent.mkdir(parents=True, exist_ok=True)
                full_path.write_text(content, encoding="utf-8")
                return ToolResult(success=True, data=f"已写入: {path}")

            elif action == "list":
                if not full_path.exists():
                    return ToolResult(success=False, error=f"目录不存在: {path}")
                entries = os.listdir(full_path)
                return ToolResult(success=True, data=entries)

            elif action == "delete":
                if full_path.exists():
                    full_path.unlink()
                    return ToolResult(success=True, data=f"已删除: {path}")
                return ToolResult(success=False, error=f"文件不存在: {path}")

            else:
                return ToolResult(success=False, error=f"未知操作: {action}")

        except Exception as e:
            return ToolResult(success=False, error=str(e))
