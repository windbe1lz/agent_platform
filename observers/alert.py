"""
observers/alert.py
异常告警 —— 当 Agent 执行失败率或延迟超过阈值时触发告警。
"""
from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Optional

logger = logging.getLogger(__name__)


@dataclass
class AlertRule:
    """告警规则"""
    name: str
    metric: str              # error_rate / latency_p99 / cost_per_hour
    threshold: float
    window_seconds: float = 300  # 滑动窗口
    cooldown_seconds: float = 600  # 冷却时间


class AlertManager:
    """
    简单的告警管理器。
    生产环境建议替换为 Prometheus AlertManager / Grafana Alerting。
    """

    def __init__(self):
        self.rules: list[AlertRule] = []
        self._callbacks: list[Callable] = []
        self._last_alerted: dict[str, float] = {}
        # 滑动窗口数据
        self._error_buffer: deque = deque()
        self._latency_buffer: deque = deque()
        import time
        self._time = time

    def add_rule(self, rule: AlertRule):
        self.rules.append(rule)
        logger.info(f"[Alert] 添加告警规则: {rule.name}")

    def on_alert(self, callback: Callable):
        """注册告警回调（如发送钉钉/飞书/邮件）"""
        self._callbacks.append(callback)

    def record_error(self, agent_name: str):
        now = self._time.time()
        self._error_buffer.append((now, agent_name))
        self._check_rules()

    def record_latency(self, agent_name: str, latency_ms: float):
        now = self._time.time()
        self._latency_buffer.append((now, agent_name, latency_ms))
        self._check_rules()

    def _check_rules(self):
        now = self._time.time()
        for rule in self.rules:
            if rule.metric == "error_rate":
                self._check_error_rate(rule, now)

    def _check_error_rate(self, rule: AlertRule, now: float):
        # 清理过期数据
        cutoff = now - rule.window_seconds
        while self._error_buffer and self._error_buffer[0][0] < cutoff:
            self._error_buffer.popleft()

        error_count = len(self._error_buffer)
        rate = error_count / max(rule.window_seconds, 1)

        if rate > rule.threshold:
            if rule.name not in self._last_alerted or (
                now - self._last_alerted[rule.name] > rule.cooldown_seconds
            ):
                self._fire_alert(rule, f"错误率 {rate:.2f}/s 超过阈值 {rule.threshold}")

    def _fire_alert(self, rule: AlertRule, message: str):
        self._last_alerted[rule.name] = self._time.time()
        logger.warning(f"[ALERT] {rule.name}: {message}")
        for cb in self._callbacks:
            try:
                cb(rule.name, message)
            except Exception as e:
                logger.error(f"[Alert] 回调执行失败: {e}")
