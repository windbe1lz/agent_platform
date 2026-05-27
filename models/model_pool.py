"""
models/model_pool.py
模型池管理 —— 复用 LLM 连接，控制并发数。
"""
from __future__ import annotations

import logging
import threading
from typing import Optional

from langchain_openai import ChatOpenAI
from config.settings import settings

logger = logging.getLogger(__name__)


class ModelPool:
    """
    LLM 连接池。
    复用 ChatOpenAI 实例（httpx 内部已有连接池），控制最大并发。
    """

    _instances: dict[str, ChatOpenAI] = {}
    _semaphore: dict[str, threading.Semaphore] = {}
    _lock = threading.Lock()

    @classmethod
    def get_llm(
        cls,
        model_name: Optional[str] = None,
        temperature: float = 0,
        max_retries: int = 2,
    ) -> ChatOpenAI:
        """
        获取或创建 LLM 实例。相同 model_name 复用同一实例。
        """
        model = model_name or settings.agent_model
        cache_key = f"{model}:{temperature}"

        if cache_key not in cls._instances:
            with cls._lock:
                if cache_key not in cls._instances:
                    logger.info(f"[ModelPool] 创建 LLM 实例: {model}")
                    cls._instances[cache_key] = ChatOpenAI(
                        model=model,
                        temperature=temperature,
                        api_key=settings.openai_api_key,
                        base_url=settings.openai_base_url,
                        max_retries=max_retries,
                    )
                    cls._semaphore[cache_key] = threading.Semaphore(
                        settings.max_concurrent_llm_calls
                    )

        return cls._instances[cache_key]

    @classmethod
    def get_supervisor_llm(cls) -> ChatOpenAI:
        """获取 Supervisor 专用模型（通常更强）"""
        return cls.get_llm(model_name=settings.supervisor_model, temperature=0)

    @classmethod
    def reset(cls):
        """重置所有连接（配置变更时调用）"""
        with cls._lock:
            cls._instances.clear()
            cls._semaphore.clear()
            logger.info("[ModelPool] 已重置所有连接")
