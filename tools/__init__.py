"""
tools/__init__.py
Agent 工具集 —— 所有工具在此注册，Agent 通过 bind_tools() 绑定。
"""
from tools.base import BaseTool, ToolResult
from tools.search_tool import SearchTool
from tools.db_query_tool import DBQueryTool
from tools.code_executor import CodeExecutorTool
from tools.file_tool import FileTool

__all__ = [
    "BaseTool",
    "ToolResult",
    "SearchTool",
    "DBQueryTool",
    "CodeExecutorTool",
    "FileTool",
]

# 工具注册表，按 tag 分类
TOOL_REGISTRY: dict[str, type[BaseTool]] = {
    "search": SearchTool,
    "database": DBQueryTool,
    "code_executor": CodeExecutorTool,
    "file": FileTool,
}
