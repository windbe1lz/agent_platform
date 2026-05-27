"""
eval/benchmark.py
回归测试 —— 每次修改 Prompt 或 Agent 逻辑后运行，确保效果不退化。
"""
from __future__ import annotations

import logging
import time

from eval.eval_dataset import EvalDataset
from eval.metrics import evaluate_routing_accuracy

logger = logging.getLogger(__name__)


async def run_benchmark(dataset_name: str, supervisor) -> dict:
    """
    运行回归测试：
    1. 加载标注数据集
    2. 逐一让 Supervisor 预测 plan
    3. 对比 ground_truth 计算准确率
    """
    dataset = EvalDataset()
    dataset.load(dataset_name)

    predictions = []
    start_time = time.monotonic()

    for sample in dataset:
        from state.agent_state import AgentState
        state = AgentState(user_input=sample["user_input"])
        result = await supervisor.run(state)

        predictions.append({
            "user_input": sample["user_input"],
            "plan": result.get("plan", []),
        })

    elapsed = time.monotonic() - start_time
    metrics = evaluate_routing_accuracy(predictions, list(dataset))

    logger.info(f"[Benchmark] {dataset_name}: plan_exact={metrics['plan_exact_match']}, "
                f"first_agent={metrics['first_agent_accuracy']}, elapsed={elapsed:.1f}s")

    return {
        **metrics,
        "elapsed_seconds": round(elapsed, 1),
    }
