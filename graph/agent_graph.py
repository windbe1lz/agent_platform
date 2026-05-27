"""
graph/agent_graph.py
LangGraph 图组装。

拓扑（支持 agent→agent 直连 + supervisor 回环）：

  START
    ↓
  supervisor ──→ [各 Agent 节点] ──→ supervisor（循环）
    ↓                ↓（可直连）         ↑
    │                ├──→ report_writer   │
    │                └──→ ...            │
    ↓（is_finished）
  human_review（interrupt_before 自动暂停）
    ↓（收到 feedback）
  supervisor
    ↓（is_finished）
  END

Agent 实例在首次构建时创建并缓存，后续复用。
"""
from __future__ import annotations

import logging
from typing import Optional

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from state.agent_state import AgentState
from router.supervisor import SupervisorNode
from router.routing import (
    route_after_supervisor,
    route_after_agent,
    route_after_human_review,
    NODE_END,
    NODE_HUMAN_REVIEW,
    NODE_SUPERVISOR,
)
from agents.implementations import build_agent
from agents.human_review import human_review_node
from agents.registry import AGENT_REGISTRY

logger = logging.getLogger(__name__)

# ── Agent 实例缓存（生命周期跟随进程）────────────────────────────────────────
_agent_cache: dict[str, object] = {}


def get_or_create_agent(name: str):
    """获取或懒创建 Agent 实例，复用模型连接"""
    if name not in _agent_cache:
        _agent_cache[name] = build_agent(name)
        logger.info(f"[Graph] 创建 Agent 实例: {name}")
    return _agent_cache[name]


# ── Agent→Agent 直连边配置（无需经过 supervisor）───────────────────────────
# 格式：{ "source_agent": ["target_agent_1", "target_agent_2"] }
# document_parser 完成后如果 plan 下一步是 report_writer 或 data_analyst 可以直接流转
AGENT_DIRECT_EDGES: dict[str, list[str]] = {
    "document_parser": ["report_writer", "data_analyst"],
    "data_analyst": ["report_writer"],
}


def route_after_agent_with_direct(state: AgentState) -> str:
    """
    增强版 Agent 后路由：支持 agent→agent 直连。
    逻辑：
    1. 有错误 → 结束
    2. 当前已完成 agent 的下一步如果在直连配置中，且 supervisor 的 plan 里下一步匹配 → 直连
    3. 否则 → 回到 supervisor
    """
    if state.error:
        logger.error(f"[Router] Agent 执行出错: {state.error}")
        return NODE_END

    # 判断是否可直连
    last_agent_name = list(state.agent_outputs.keys())[-1] if state.agent_outputs else None
    if last_agent_name and last_agent_name in AGENT_DIRECT_EDGES:
        direct_targets = AGENT_DIRECT_EDGES[last_agent_name]
        # plan 中下一步的 agent 是否在直连目标中
        if state.plan and state.plan_index < len(state.plan):
            next_in_plan = state.plan[state.plan_index]
            if next_in_plan in direct_targets:
                logger.info(f"[Router] 直连: {last_agent_name} → {next_in_plan}")
                return next_in_plan

    return NODE_SUPERVISOR


def build_graph(checkpointer=None) -> StateGraph:
    """
    构建并编译完整的多智能体图。
    checkpointer：传入 MemorySaver()（开发）或 PostgresSaver（生产）。
    """
    builder = StateGraph(AgentState)

    # ── 添加 Supervisor 节点 ────────────────────────────────────────────────
    supervisor = SupervisorNode()
    builder.add_node(NODE_SUPERVISOR, supervisor)

    # ── 添加所有注册的 Agent 节点（使用缓存的实例）─────────────────────────
    for agent_name in AGENT_REGISTRY:
        agent_instance = get_or_create_agent(agent_name)
        builder.add_node(agent_name, agent_instance)

    # ── 添加 Human Review 节点 ──────────────────────────────────────────────
    builder.add_node(NODE_HUMAN_REVIEW, human_review_node)

    # ── 入口边：START → supervisor ──────────────────────────────────────────
    builder.add_edge(START, NODE_SUPERVISOR)

    # ── Supervisor 的条件路由 ───────────────────────────────────────────────
    supervisor_targets = {
        **{name: name for name in AGENT_REGISTRY},
        NODE_HUMAN_REVIEW: NODE_HUMAN_REVIEW,
        NODE_END: END,
    }
    builder.add_conditional_edges(
        NODE_SUPERVISOR,
        route_after_supervisor,
        supervisor_targets,
    )

    # ── 每个 Agent 执行完后：支持直连或回 Supervisor ─────────────────────
    # 动态计算每个 agent 的可能目标
    for agent_name in AGENT_REGISTRY:
        direct_targets = AGENT_DIRECT_EDGES.get(agent_name, [])
        targets = {
            NODE_SUPERVISOR: NODE_SUPERVISOR,
            NODE_END: END,
        }
        for dt in direct_targets:
            if dt in AGENT_REGISTRY:
                targets[dt] = dt

        builder.add_conditional_edges(
            agent_name,
            route_after_agent_with_direct,
            targets,
        )

    # ── Human Review 执行完后的路由 ─────────────────────────────────────────
    builder.add_conditional_edges(
        NODE_HUMAN_REVIEW,
        route_after_human_review,
        {NODE_SUPERVISOR: NODE_SUPERVISOR, NODE_END: END},
    )

    # ── 编译图 ──────────────────────────────────────────────────────────────
    cp = checkpointer or MemorySaver()
    graph = builder.compile(
        checkpointer=cp,
        interrupt_before=[NODE_HUMAN_REVIEW],
    )

    logger.info(f"[Graph] 多智能体图编译完成，Agent 数={len(AGENT_REGISTRY)}")
    return graph


# ── 单例（可被 service 层直接 import）────────────────────────────────────────
_graph_instance: Optional[StateGraph] = None


def get_graph() -> StateGraph:
    global _graph_instance
    if _graph_instance is None:
        _graph_instance = build_graph()
    return _graph_instance


def reset_graph():
    """重置图实例（开发/测试用）"""
    global _graph_instance
    _agent_cache.clear()
    _graph_instance = None
