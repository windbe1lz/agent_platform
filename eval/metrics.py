"""
eval/metrics.py
评测指标 —— 路由准确率、端到端成功率、平均耗时等。
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def evaluate_routing_accuracy(
    predictions: list[dict],
    ground_truth: list[dict],
) -> dict:
    """
    评估 Supervisor 路由准确率。

    predictions: [{"user_input": "...", "plan": ["agent_a", "agent_b"], ...}]
    ground_truth: [{"user_input": "...", "expected_plan": ["agent_a", "agent_b"], ...}]
    """
    if len(predictions) != len(ground_truth):
        raise ValueError("预测集和真实集长度不一致")

    total = len(predictions)
    plan_exact_match = 0
    first_agent_match = 0

    for pred, gt in zip(predictions, ground_truth):
        pred_plan = pred.get("plan", [])
        gt_plan = gt.get("expected_plan", [])

        if pred_plan == gt_plan:
            plan_exact_match += 1

        if pred_plan and gt_plan and pred_plan[0] == gt_plan[0]:
            first_agent_match += 1

    return {
        "total_samples": total,
        "plan_exact_match": round(plan_exact_match / total, 4),
        "first_agent_accuracy": round(first_agent_match / total, 4),
    }


def evaluate_end_to_end(
    success_count: int,
    total_count: int,
    avg_latency_ms: float,
    avg_tokens: int,
) -> dict:
    """端到端评估指标"""
    return {
        "success_rate": round(success_count / total_count, 4) if total_count > 0 else 0,
        "total_runs": total_count,
        "avg_latency_ms": round(avg_latency_ms, 0),
        "avg_tokens_per_run": avg_tokens,
    }
