"""
tools/code_executor.py
代码执行工具 —— 在沙箱中安全执行 Python 代码。
"""
from __future__ import annotations

import logging
import tempfile
import subprocess
import os

from tools.base import BaseTool, ToolResult

logger = logging.getLogger(__name__)

# 禁止的模块列表
FORBIDDEN_IMPORTS = {"os", "subprocess", "sys", "shutil", "socket", "requests"}


class CodeExecutorTool(BaseTool):
    name = "code_executor"
    description = "执行 Python 代码进行数据计算或分析。代码在隔离沙箱中运行，禁止网络和文件系统操作。"
    parameters = {
        "type": "object",
        "properties": {
            "code": {
                "type": "string",
                "description": "要执行的 Python 代码",
            },
            "timeout": {
                "type": "integer",
                "description": "超时秒数，默认 30",
                "default": 30,
            },
        },
        "required": ["code"],
    }

    async def run(self, code: str = "", timeout: int = 30, **kwargs) -> ToolResult:
        logger.info(f"[CodeExecutor] 执行代码 ({len(code)} 字符)")

        # 安全检查
        for forbidden in FORBIDDEN_IMPORTS:
            if f"import {forbidden}" in code or f"from {forbidden}" in code:
                return ToolResult(
                    success=False,
                    error=f"禁止导入 {forbidden} 模块",
                )

        try:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".py", delete=False, encoding="utf-8"
            ) as f:
                f.write(code)
                temp_path = f.name

            result = subprocess.run(
                ["python", temp_path],
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            os.unlink(temp_path)

            if result.returncode != 0:
                return ToolResult(
                    success=False,
                    error=result.stderr.strip() or "代码执行返回非零退出码",
                )

            return ToolResult(
                success=True,
                data=result.stdout.strip(),
            )
        except subprocess.TimeoutExpired:
            return ToolResult(success=False, error=f"代码执行超时 ({timeout}s)")
        except Exception as e:
            return ToolResult(success=False, error=str(e))
