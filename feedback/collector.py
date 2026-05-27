"""
feedback/collector.py
用户反馈收集 —— 点赞/点踩、评分、文本评价。
用于评估 Agent 质量和优化 Supervisor 路由策略。
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Literal, Optional

logger = logging.getLogger(__name__)


class FeedbackCollector:
    """
    用户反馈收集器。
    支持本地文件存储（生产换数据库）。
    """

    def __init__(self, storage_path: str = "./feedback_data"):
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)

    def record(
        self,
        thread_id: str,
        user_id: Optional[str],
        rating: Literal["up", "down"],
        comment: str = "",
        agent_trace: Optional[list[str]] = None,
    ):
        """记录一条用户反馈"""
        record = {
            "timestamp": time.time(),
            "thread_id": thread_id,
            "user_id": user_id,
            "rating": rating,
            "comment": comment,
            "agent_trace": agent_trace or [],   # 执行过程经过了哪些 agent
        }

        # 追加写入当日文件
        date_str = time.strftime("%Y-%m-%d")
        file_path = self.storage_path / f"feedback_{date_str}.jsonl"
        with open(file_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        logger.info(f"[Feedback] {rating} | thread={thread_id} | {comment[:50]}")

    def get_stats(self, days: int = 7) -> dict:
        """获取最近 N 天的反馈统计"""
        import glob

        up_count = 0
        down_count = 0

        for file_path in glob.glob(str(self.storage_path / "feedback_*.jsonl")):
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        record = json.loads(line)
                        if record["rating"] == "up":
                            up_count += 1
                        else:
                            down_count += 1
                    except Exception:
                        pass

        total = up_count + down_count
        return {
            "total": total,
            "up": up_count,
            "down": down_count,
            "approval_rate": round(up_count / total, 3) if total > 0 else 0,
        }
