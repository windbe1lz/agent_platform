"""
tools/base.py
工具基类 —— 所有 Agent 工具继承此类。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional, Callable


@dataclass
class ToolResult:
    """工具执行结果"""
    success: bool
    data: Any = None
    error: Optional[str] = None
    metadata: dict = field(default_factory=dict)


class BaseTool(ABC):
    """Agent 工具抽象基类"""

    @property
    @abstractmethod
    def name(self) -> str:
        """工具唯一名称"""
        ...

    @property
    @abstractmethod
    def description(self) -> str:
        """工具功能描述（给 LLM 看的）"""
        ...

    @property
    @abstractmethod
    def parameters(self) -> dict[str, Any]:
        """工具参数 JSON Schema"""
        ...

    @abstractmethod
    async def run(self, **kwargs) -> ToolResult:
        """执行工具逻辑"""
        ...

    def to_langchain_tool(self) -> Callable:
        """
        转换为 LangChain 兼容的 Tool 格式，
        可直接通过 llm.bind_tools([tool.to_langchain_tool()]) 绑定。
        """
        from langchain_core.tools import tool

        name = self.name
        description = self.description

        @tool(name, description=description)
        def _tool_wrapper(**kwargs):
            import asyncio
            result = asyncio.run(self.run(**kwargs))
            if not result.success:
                raise RuntimeError(result.error or "工具执行失败")
            return result.data

        return _tool_wrapper

    def to_openai_tool(self) -> dict:
        """转换为 OpenAI Function Calling 格式"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }
