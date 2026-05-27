"""
eval/eval_dataset.py
评测数据集管理 —— 用于回归测试和 Supervisor 路由准确率评测。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional


class EvalDataset:
    """评测数据集"""

    def __init__(self, dataset_path: str = "./eval/datasets"):
        self.dataset_path = Path(dataset_path)
        self.dataset_path.mkdir(parents=True, exist_ok=True)
        self._samples: list[dict] = []

    def add_sample(
        self,
        user_input: str,
        expected_plan: list[str],
        expected_final_agent: Optional[str] = None,
        tags: Optional[list[str]] = None,
    ):
        """添加一条评测样本"""
        self._samples.append({
            "user_input": user_input,
            "expected_plan": expected_plan,
            "expected_final_agent": expected_final_agent,
            "tags": tags or [],
        })

    def load(self, name: str):
        """从 JSONL 文件加载数据集"""
        file_path = self.dataset_path / f"{name}.jsonl"
        self._samples = []
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self._samples.append(json.loads(line))

    def save(self, name: str):
        """保存数据集"""
        file_path = self.dataset_path / f"{name}.jsonl"
        with open(file_path, "w", encoding="utf-8") as f:
            for sample in self._samples:
                f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    def __len__(self) -> int:
        return len(self._samples)

    def __iter__(self):
        return iter(self._samples)
