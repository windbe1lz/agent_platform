"""
router/supervisor.py
Supervisor 节点 —— 多智能体调度核心。

职责：
1. 理解用户意图，生成有序执行计划（plan）
2. 每轮根据当前进度决定 next_agent，支持动态重规划
3. 检测是否需要人工审核（requires_human_review）
4. 判断全流程是否结束（is_finished）
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any, Optional

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from state.agent_state import AgentState, StateUpdate
from agents.registry import list_agents_for_supervisor, AGENT_REGISTRY
from prompts.prompt_loader import load_prompt

logger = logging.getLogger(__name__)


# ── Supervisor 结构化输出模型 ─────────────────────────────────────────────────
class SupervisorDecision(BaseModel):
    """Supervisor 每次决策的结构化输出"""
    plan: list[str] = Field(
        default_factory=list,
        description="完整的有序执行计划（agent name 列表），首次规划时必填，后续可为空（沿用已有 plan）"
    )
    plan_adjusted: bool = Field(
        default=False,
        description="是否对原有 plan 进行了调整（动态重规划标志）"
    )
    next_agent: Optional[str] = Field(
        default=None,
        description="本轮执行的 agent 名称，结束时为 null"
    )
    requires_human_review: bool = Field(
        default=False,
        description="是否需要人工介入审核"
    )
    is_finished: bool = Field(
        default=False,
        description="是否全部任务完成"
    )
    reasoning: str = Field(
        default="",
        description="简要说明本次决策原因"
    )


# ── Supervisor 系统提示 ───────────────────────────────────────────────────────
# 已重构：从 prompts/templates/supervisor.yaml 动态加载


class SupervisorNode:
    """Supervisor 节点，可直接作为 LangGraph node 函数使用。
    支持：structured output 解析、JSON fallback、自动 retry。
    """

    MAX_RETRIES = 2

    def __init__(self, llm: ChatOpenAI | None = None):
        from config.settings import settings
        self.llm = llm or ChatOpenAI(
            base_url=settings.openai_base_url,
            model=settings.supervisor_model,
            temperature=0,
            api_key=settings.openai_api_key,
        )
        # 尝试绑定 structured output；如果不支持的模型则走 fallback
        try:
            self.structured_llm = self.llm.with_structured_output(SupervisorDecision)
            self._use_structured = True
        except Exception:
            logger.warning("[Supervisor] 当前模型不支持 structured output，使用 JSON fallback")
            self.structured_llm = None
            self._use_structured = False

    async def __call__(self, state: AgentState) -> StateUpdate:
        return await self.run(state)

    async def run(self, state: AgentState) -> StateUpdate:
        logger.info(f"[Supervisor] plan={state.plan}, index={state.plan_index}")

        # 动态加载 prompt 模板
        system_prompt_template = load_prompt("supervisor")
        system_prompt = system_prompt_template.format(
            agent_descriptions=list_agents_for_supervisor()
        )
        context_summary = self._build_context_summary(state)
        user_msg = (
            f"用户请求：{state.user_input}\n\n"
            f"当前状态：\n{context_summary}"
        )

        # 尝试 structured output，失败则退化为 JSON 解析 + retry
        decision = None
        last_error = None

        for attempt in range(self.MAX_RETRIES + 1):
            try:
                if self._use_structured and self.structured_llm:
                    decision = await self._try_structured(system_prompt, user_msg)
                else:
                    decision = await self._try_json_fallback(system_prompt, user_msg)

                if decision is not None:
                    break
            except Exception as e:
                last_error = e
                logger.warning(f"[Supervisor] 第 {attempt + 1} 次尝试失败: {e}")

        if decision is None:
            logger.error(f"[Supervisor] 所有尝试均失败，最后错误: {last_error}")
            return {"error": f"Supervisor 决策失败: {last_error}", "is_finished": True}

        logger.info(f"[Supervisor] 决策: next={decision.next_agent}, "
                    f"plan_adjusted={decision.plan_adjusted}, "
                    f"finished={decision.is_finished}")

        # 动态重规划：如果 plan_adjusted 且有新 plan，则替换
        new_plan = decision.plan if (decision.plan_adjusted and decision.plan) else (decision.plan or state.plan)
        next_agent = decision.next_agent

        # 校验 next_agent 合法性
        if next_agent and next_agent not in AGENT_REGISTRY:
            logger.warning(f"[Supervisor] 返回了未注册的 agent: {next_agent}，已忽略")
            next_agent = None

        # 如果 plan 变了（动态重规划），重置 plan_index
        plan_index = 0 if decision.plan_adjusted else state.plan_index

        return {
            "plan": new_plan,
            "plan_index": plan_index,
            "next_agent": next_agent,
            "requires_human_review": decision.requires_human_review,
            "is_finished": decision.is_finished,
        }

    async def _try_structured(self, system_prompt: str, user_msg: str) -> SupervisorDecision:
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_msg),
        ]
        return await self.structured_llm.ainvoke(messages)

    async def _try_json_fallback(self, system_prompt: str, user_msg: str) -> SupervisorDecision:
        """JSON 模式 fallback，含正则提取容错"""
        json_prompt = system_prompt + "\n\n【重要】只输出 JSON，不要有任何额外文字。"
        messages = [
            SystemMessage(content=json_prompt),
            HumanMessage(content=user_msg),
        ]
        response = await self.llm.ainvoke(messages)
        text = response.content.strip()

        # 尝试直接解析
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            # 尝试从文本中提取 JSON 块
            extracted = self._extract_json(text)
            if extracted is None:
                raise ValueError(f"无法从 LLM 输出中提取 JSON: {text[:200]}")
            data = json.loads(extracted)

        return SupervisorDecision(**data)

    @staticmethod
    def _extract_json(text: str) -> Optional[str]:
        """从 LLM 输出中提取 JSON 片段（容错）"""
        # 尝试匹配 ```json ... ``` 代码块
        match = re.search(r"```json\s*(.*?)\s*```", text, re.DOTALL)
        if match:
            return match.group(1)
        # 尝试匹配 { ... } 最外层
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            return match.group(0)
        return None

    def _build_context_summary(self, state: AgentState) -> str:
        lines = [
            f"- 执行计划: {state.plan}",
            f"- 当前步骤: {state.plan_index}/{len(state.plan)}" if state.plan else "- 当前步骤: 尚未制定计划",
            f"- 已完成 Agent: {list(state.agent_outputs.keys())}",
            f"- 上传文件数: {len(state.uploaded_files)}",
        ]
        if state.error:
            lines.append(f"- 上一步错误: {state.error}")
        if state.human_feedback:
            lines.append(f"- 人工反馈: {state.human_feedback}")
        # 追加已完成 agent 的结果摘要，帮助 Supervisor 做动态重规划
        if state.agent_outputs:
            lines.append("- 已完成 Agent 的输出摘要：")
            for name, output in state.agent_outputs.items():
                result_str = str(output.result)[:200]
                lines.append(f"  [{name}]: {result_str}")
        return "\n".join(lines)
