"""
router/routing.py
LangGraph conditional_edges 使用的路由函数。
根据 State 中 Supervisor 的决策，返回下一个节点名称。
"""
from __future__ import annotations

import logging
from state.agent_state import AgentState

logger = logging.getLogger(__name__)

# 特殊节点名称常量
NODE_END = "__end__"
NODE_HUMAN_REVIEW = "human_review"
NODE_SUPERVISOR = "supervisor"


def route_after_supervisor(state: AgentState) -> str:
    """
    Supervisor 节点执行后的路由逻辑：
    - is_finished=True  → 结束
    - requires_human_review=True → 转人工审核节点
    - 否则 → 路由到 next_agent 对应节点
    """
    if state.is_finished:
        logger.info("[Router] 流程结束")
        return NODE_END

    if state.requires_human_review:
        logger.info("[Router] 需要人工审核，路由到 human_review")
        return NODE_HUMAN_REVIEW

    next_agent = state.next_agent
    if not next_agent:
        logger.warning("[Router] next_agent 为空，流程结束")
        return NODE_END

    logger.info(f"[Router] 路由到 Agent: {next_agent}")
    return next_agent


def route_after_agent(state: AgentState) -> str:
    """
    普通 Agent 节点执行后的路由逻辑：
    - 有错误 → 结束（可扩展为重试或报警）
    - 否则 → 回到 Supervisor 继续决策
    """
    if state.error:
        logger.error(f"[Router] Agent 执行出错: {state.error}")
        return NODE_END

    return NODE_SUPERVISOR


def route_after_human_review(state: AgentState) -> str:
    """
    人工审核节点后的路由：
    - 收到反馈 → 回到 Supervisor 继续
    - 未收到  → 保持等待（实际由 interrupt 机制控制）
    """
    if state.human_feedback:
        return NODE_SUPERVISOR
    return NODE_END
