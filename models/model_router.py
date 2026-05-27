"""
models/model_router.py
模型路由器 —— 根据任务复杂度自动分配模型等级。
简单任务（QA 问答）→ 轻量模型，复杂任务（报告生成）→ 强模型。
"""
from __future__ import annotations

import logging
from enum import Enum

logger = logging.getLogger(__name__)


class TaskComplexity(str, Enum):
    LOW = "low"       # 简单问答 → gpt-4o-mini
    MEDIUM = "medium"  # 解析/分析 → gpt-4o
    HIGH = "high"      # 报告生成/规划 → gpt-4o / claude-sonnet-4-6


# Agent → 复杂度映射
AGENT_COMPLEXITY_MAP: dict[str, TaskComplexity] = {
    "document_parser": TaskComplexity.MEDIUM,
    "data_analyst": TaskComplexity.MEDIUM,
    "report_writer": TaskComplexity.HIGH,
    "qa_agent": TaskComplexity.LOW,
}

# 复杂度 → 模型映射
COMPLEXITY_MODEL_MAP: dict[TaskComplexity, str] = {
    TaskComplexity.LOW: "gpt-4o-mini",
    TaskComplexity.MEDIUM: "gpt-4o",
    TaskComplexity.HIGH: "gpt-4o",
}


def get_model_for_agent(agent_name: str) -> str:
    """根据 Agent 类型返回推荐模型"""
    complexity = AGENT_COMPLEXITY_MAP.get(agent_name, TaskComplexity.MEDIUM)
    return COMPLEXITY_MODEL_MAP[complexity]


def get_model_for_task(complexity: TaskComplexity) -> str:
    """根据任务复杂度返回推荐模型"""
    return COMPLEXITY_MODEL_MAP[complexity]
