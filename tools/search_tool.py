"""
tools/search_tool.py
联网搜索工具 —— Agent 可通过此工具检索外部信息。
"""
from __future__ import annotations

import logging
from typing import Any

from tools.base import BaseTool, ToolResult

logger = logging.getLogger(__name__)


class SearchTool(BaseTool):
    name = "web_search"
    description = "搜索互联网获取最新信息。当需要查询实时数据、新闻、或不确定的事实时使用。"
    parameters = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "搜索关键词",
            },
            "max_results": {
                "type": "integer",
                "description": "最大返回结果数，默认 5",
                "default": 5,
            },
        },
        "required": ["query"],
    }

    async def run(self, query: str = "", max_results: int = 5, **kwargs) -> ToolResult:
        logger.info(f"[SearchTool] 搜索: {query}")

        try:
            # 接入你现有的搜索 API（Bing / Google / Tavily）
            # 这里提供 Tavily 接入示例
            import os
            api_key = os.getenv("TAVILY_API_KEY")
            if not api_key:
                return ToolResult(
                    success=False,
                    error="搜索服务未配置 TAVILY_API_KEY",
                )

            from tavily import TavilyClient
            client = TavilyClient(api_key=api_key)
            response = client.search(query=query, max_results=max_results)

            results = response.get("results", [])
            return ToolResult(
                success=True,
                data=results,
                metadata={"count": len(results)},
            )
        except ImportError:
            logger.warning("tavily-python 未安装，回退为空结果")
            return ToolResult(
                success=True,
                data=[{"content": f"（搜索功能待配置 API Key）查询: {query}"}],
                metadata={"source": "mock"},
            )
        except Exception as e:
            return ToolResult(success=False, error=str(e))
