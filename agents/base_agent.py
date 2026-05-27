"""
agents/base_agent.py
所有 Agent 的抽象基类。
统一封装：工具绑定、错误处理、日志、plan_index 递增、输出写回 State。
所有 I/O 方法均为 async，与 LangGraph ainvoke 兼容。
"""
from __future__ import annotations

import logging
import traceback
from abc import ABC, abstractmethod
from typing import Any

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from state.agent_state import AgentState, AgentOutput, StateUpdate
from models.model_pool import ModelPool
from models.model_router import get_model_for_agent

logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    """
    继承此类并实现 execute() 方法即可接入多智能体框架。
    支持绑定工具：在子类 __init__ 中调用 self.bind_tools([...]) 即可。
    """

    agent_name: str = ""
    _tools: list = []
    max_tool_rounds: int = 10

    def __init__(self):
        model_name = get_model_for_agent(self.agent_name)
        self.llm = ModelPool.get_llm(model_name=model_name, temperature=0)

    def bind_tools(self, tools: list):
        """绑定工具列表，使 Agent 具备工具调用能力"""
        self._tools = tools
        langchain_tools = []
        for t in tools:
            if hasattr(t, "to_langchain_tool"):
                langchain_tools.append(t.to_langchain_tool())
            elif callable(t):
                langchain_tools.append(t)
        if langchain_tools:
            self.llm = self.llm.bind_tools(langchain_tools)

    @abstractmethod
    async def execute(self, state: AgentState) -> dict[str, Any]:
        """
        核心业务逻辑（异步）。
        返回值：
        {
            "result": "生成的报告内容",
            "metadata": {"pages": 3},
            "context": {"custom_key": value},  # 可选，写入共享 context
        }
        """
        ...

    def get_system_prompt(self, state: AgentState) -> str:
        """子类可重写以提供定制的 system prompt"""
        return ""

    async def __call__(self, state: AgentState) -> StateUpdate:
        """LangGraph async node 入口"""
        logger.info(f"[{self.agent_name}] 开始执行，plan_index={state.plan_index}")
        try:
            if self._tools:
                raw_output = await self._execute_with_tools(state)
            else:
                raw_output = await self.execute(state)

            agent_output = AgentOutput(
                agent_name=self.agent_name,
                result=raw_output.get("result"),
                metadata=raw_output.get("metadata", {}),
            )

            context_update = dict(state.context)
            context_update[f"{self.agent_name}_result"] = raw_output.get("result")
            if extra_context := raw_output.get("context", {}):
                context_update.update(extra_context)

            logger.info(f"[{self.agent_name}] 执行成功")
            return {
                "agent_outputs": {**state.agent_outputs, self.agent_name: agent_output},
                "context": context_update,
                "plan_index": state.plan_index + 1,
                "error": None,
            }
        except Exception as e:
            logger.error(f"[{self.agent_name}] 执行异常: {traceback.format_exc()}")
            return {
                "error": f"[{self.agent_name}] {str(e)}",
                "plan_index": state.plan_index,
            }

    async def _execute_with_tools(self, state: AgentState) -> dict[str, Any]:
        """工具调用循环（异步），LLM 可多轮调用工具获取信息"""
        system_prompt = self.get_system_prompt(state)
        messages = []

        if system_prompt:
            messages.append(SystemMessage(content=system_prompt))

        context_str = self._build_tool_context(state)
        messages.append(HumanMessage(content=context_str))

        for _ in range(self.max_tool_rounds):
            response = await self.llm.ainvoke(messages)
            messages.append(response)

            tool_calls = getattr(response, "tool_calls", None)
            if not tool_calls:
                return {"result": response.content}

            for tc in tool_calls:
                tool_name = tc.get("name")
                tool_args = tc.get("args", {})
                result = await self._invoke_tool(tool_name, tool_args)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.get("id", ""),
                    "content": str(result),
                })

        last_msg = messages[-1]
        content = last_msg.content if hasattr(last_msg, "content") else str(last_msg)
        return {"result": content}

    async def _invoke_tool(self, tool_name: str, args: dict) -> str:
        """执行指定的工具（异步）"""
        for tool in self._tools:
            if hasattr(tool, "name") and tool.name == tool_name:
                try:
                    result = await tool.run(**args)
                    if hasattr(result, "success"):
                        return str(result.data) if result.success else f"工具执行失败: {result.error}"
                    return str(result)
                except Exception as e:
                    return f"工具调用异常: {e}"
        return f"未找到工具: {tool_name}"

    def _build_tool_context(self, state: AgentState) -> str:
        parts = [f"用户请求：{state.user_input}"]
        if state.uploaded_files:
            parts.append(f"\n上传文件：{len(state.uploaded_files)} 个")
            for f in state.uploaded_files:
                parts.append(f"  - {f.filename}")
        if state.context:
            parts.append("\n已有上下文：")
            for k, v in state.context.items():
                parts.append(f"  {k}: {str(v)[:300]}")
        return "\n".join(parts)
