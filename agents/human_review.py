"""
agents/human_review.py
Human-in-the-loop 节点。
使用 LangGraph 的 interrupt() 机制暂停图执行，等待外部注入人工反馈，
前端通过 /resume 接口传入 human_feedback 后图恢复运行。
"""
from __future__ import annotations

import logging
from langgraph.types import interrupt  # LangGraph >= 0.2

from state.agent_state import AgentState, StateUpdate

logger = logging.getLogger(__name__)


async def human_review_node(state: AgentState) -> StateUpdate:
    """
    暂停执行，向前端返回当前产物供人工审核。
    前端看到暂停后，通过 graph.aupdate_state() + graph.ainvoke() 恢复。
    """
    # 取最新产物给人工查看
    latest_output = None
    if state.agent_outputs:
        last_agent = list(state.agent_outputs.keys())[-1]
        latest_output = state.agent_outputs[last_agent].result

    logger.info(f"[HumanReview] 等待人工审核，暂停执行")

    # interrupt() 会抛出 GraphInterrupt 异常，LangGraph 捕获后暂停
    # 传入的 dict 会作为 "interrupt payload" 返回给调用方（前端可展示）
    feedback = interrupt({
        "message": "请审核以下内容并提供反馈（直接回复'通过'或填写修改意见）：",
        "content_to_review": latest_output,
        "current_plan": state.plan,
        "plan_progress": f"{state.plan_index}/{len(state.plan)}",
    })

    # 图恢复后，feedback 是人工填写的内容
    logger.info(f"[HumanReview] 收到人工反馈: {feedback}")

    return {
        "human_feedback": str(feedback),
        "requires_human_review": False,  # 重置标志
    }
