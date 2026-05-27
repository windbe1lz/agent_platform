"""
feedback/annotation_store.py
标注数据存储 —— 收集高质量执行轨迹，用于 fine-tune Supervisor 路由模型。
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class AnnotationStore:
    """
    标注数据管理。
    采集用户反馈为 "好" 的完整执行轨迹，作为 fine-tune 的训练数据。
    """

    def __init__(self, storage_path: str = "./annotation_data"):
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)

    def save_trajectory(
        self,
        user_input: str,
        plan: list[str],
        agent_outputs: dict,
        final_result: Optional[str],
        rating: str,
    ):
        """
        保存一条执行轨迹。
        格式符合 OpenAI fine-tune JSONL 要求。
        """
        # 构造训练样本：用户输入 → 正确的 plan
        sample = {
            "messages": [
                {"role": "system", "content": "你是多智能体调度器，请根据用户需求输出执行计划。"},
                {"role": "user", "content": user_input},
                {"role": "assistant", "content": json.dumps({"plan": plan}, ensure_ascii=False)},
            ],
            "metadata": {
                "rating": rating,
                "final_result": final_result[:500] if final_result else "",
            },
        }

        file_path = self.storage_path / "annotations.jsonl"
        with open(file_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")

        logger.info(f"[Annotation] 保存轨迹 rating={rating}, plan={plan}")

    def load_dataset(self) -> list[dict]:
        """加载所有标注数据，返回训练数据集"""
        samples = []
        file_path = self.storage_path / "annotations.jsonl"
        if file_path.exists():
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        samples.append(json.loads(line))
        return samples
