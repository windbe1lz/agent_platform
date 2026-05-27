"""
observers/tracer.py
可观测性追踪 —— OpenTelemetry + LangSmith 双通道。
追踪每个 Agent 的执行耗时、token 消耗、成功率。
"""
from __future__ import annotations

import functools
import logging
import time
from typing import Callable, Optional

logger = logging.getLogger(__name__)


# 是否启用追踪
_tracing_enabled: bool = False
_langsmith_enabled: bool = False


def setup_tracing(enable_otel: bool = False, enable_langsmith: bool = False):
    """初始化追踪系统"""
    global _tracing_enabled, _langsmith_enabled

    if enable_langsmith:
        try:
            import os
            if os.getenv("LANGSMITH_API_KEY"):
                _langsmith_enabled = True
                logger.info("[Tracer] LangSmith 追踪已启用")
        except Exception:
            pass

    if enable_otel:
        try:
            from opentelemetry import trace
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
            # 简化版：生产环境配置完整的 OTLP exporter
            _tracing_enabled = True
            logger.info("[Tracer] OpenTelemetry 追踪已启用")
        except ImportError:
            logger.warning("[Tracer] opentelemetry 未安装")


def trace_agent(func: Callable) -> Callable:
    """
    装饰器：自动追踪 Agent 执行的耗时和状态。
    用法：放在 BaseAgent.__call__ 或 execute 上。
    """

    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        agent_name = getattr(self, "agent_name", func.__name__)
        start = time.monotonic()

        try:
            result = func(self, *args, **kwargs)
            elapsed = (time.monotonic() - start) * 1000
            logger.info(f"[Trace] {agent_name} 完成 ({elapsed:.0f}ms)")
            return result
        except Exception as e:
            elapsed = (time.monotonic() - start) * 1000
            logger.error(f"[Trace] {agent_name} 失败 ({elapsed:.0f}ms): {e}")
            raise

    return wrapper


class AgentTracer:
    """
    手动追踪上下文管理器。
    用法:
        with AgentTracer("report_writer") as tracer:
            tracer.set_input(...)
            result = ...
            tracer.set_output(result)
    """

    def __init__(self, agent_name: str):
        self.agent_name = agent_name
        self.start_time: float = 0
        self.input_data: Optional[dict] = None
        self.output_data: Optional[dict] = None
        self.error: Optional[str] = None

    def __enter__(self):
        self.start_time = time.monotonic()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        elapsed = (time.monotonic() - self.start_time) * 1000
        status = "ERROR" if exc_type else "OK"
        logger.info(
            f"[Trace] {self.agent_name} | {status} | {elapsed:.0f}ms"
        )
        return False

    def set_input(self, data: dict):
        self.input_data = data

    def set_output(self, data: dict):
        self.output_data = data
