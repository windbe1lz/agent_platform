"""
sandbox/agent_executor.py
Agent 执行沙箱 —— 超时控制、资源限制、隔离执行。
"""
from __future__ import annotations

import asyncio
import logging
import signal
from contextlib import contextmanager
from typing import Any, Callable

logger = logging.getLogger(__name__)


class AgentSandbox:
    """
    Agent 执行沙箱。
    提供超时控制、异常隔离、并发限制。
    """

    def __init__(
        self,
        default_timeout: float = 300,   # 单次执行默认超时 5 分钟
        max_concurrency: int = 10,       # 最大并发数
    ):
        self.default_timeout = default_timeout
        self._semaphore = asyncio.Semaphore(max_concurrency)

    async def execute(
        self,
        agent_name: str,
        fn: Callable,
        *args,
        timeout: float | None = None,
        **kwargs,
    ) -> Any:
        """
        在沙箱中执行 Agent，带超时和并发控制。

        用法:
            sandbox = AgentSandbox()
            result = await sandbox.execute(
                "report_writer",
                agent_instance.execute,
                state
            )
        """
        effective_timeout = timeout or self.default_timeout

        async with self._semaphore:
            try:
                logger.info(f"[Sandbox] 开始执行 {agent_name} (timeout={effective_timeout}s)")
                if asyncio.iscoroutinefunction(fn):
                    result = await asyncio.wait_for(
                        fn(*args, **kwargs),
                        timeout=effective_timeout,
                    )
                else:
                    # 在线程池中执行同步函数
                    result = await asyncio.wait_for(
                        asyncio.to_thread(fn, *args, **kwargs),
                        timeout=effective_timeout,
                    )
                logger.info(f"[Sandbox] {agent_name} 执行完成")
                return result

            except asyncio.TimeoutError:
                logger.error(f"[Sandbox] {agent_name} 执行超时 ({effective_timeout}s)")
                raise TimeoutError(f"Agent {agent_name} 执行超时 ({effective_timeout}s)")

            except Exception as e:
                logger.error(f"[Sandbox] {agent_name} 执行异常: {e}")
                raise
