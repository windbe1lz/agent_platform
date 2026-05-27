"""
observers/cost_tracker.py
Token 用量与成本追踪。
"""
from __future__ import annotations

import logging
from collections import defaultdict
from typing import Optional

logger = logging.getLogger(__name__)

# 模型定价（USD / 1M tokens），定期更新
MODEL_PRICING: dict[str, dict[str, float]] = {
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4": {"input": 30.00, "output": 60.00},
    "claude-sonnet-4-6": {"input": 3.00, "output": 15.00},
    "claude-opus-4-7": {"input": 15.00, "output": 75.00},
}


class CostTracker:
    """追踪每次调用的 token 消耗和成本"""

    def __init__(self):
        self._usage: dict[str, list[dict]] = defaultdict(list)

    def record(
        self,
        thread_id: str,
        agent_name: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
    ):
        """记录一次调用的用量"""
        pricing = MODEL_PRICING.get(model, {"input": 0, "output": 0})
        cost = (
            input_tokens / 1_000_000 * pricing["input"]
            + output_tokens / 1_000_000 * pricing["output"]
        )

        record = {
            "agent": agent_name,
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost_usd": round(cost, 6),
        }
        self._usage[thread_id].append(record)

    def get_thread_cost(self, thread_id: str) -> float:
        """获取某个会话的总成本"""
        return sum(r["cost_usd"] for r in self._usage.get(thread_id, []))

    def get_total_cost(self) -> float:
        """获取全部会话的总成本"""
        return sum(
            r["cost_usd"]
            for records in self._usage.values()
            for r in records
        )

    def get_summary(self) -> dict:
        """成本汇总"""
        agent_costs = defaultdict(float)
        model_costs = defaultdict(float)
        total_tokens = 0

        for records in self._usage.values():
            for r in records:
                agent_costs[r["agent"]] += r["cost_usd"]
                model_costs[r["model"]] += r["cost_usd"]
                total_tokens += r["input_tokens"] + r["output_tokens"]

        return {
            "total_cost_usd": round(sum(agent_costs.values()), 4),
            "total_tokens": total_tokens,
            "by_agent": dict(agent_costs),
            "by_model": dict(model_costs),
        }


# 全局单例
cost_tracker = CostTracker()
