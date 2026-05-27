"""
models/fallback.py
模型降级策略 —— 主模型不可用时自动切换备选。
"""
from __future__ import annotations

import logging
from typing import Optional

from langchain_openai import ChatOpenAI
from config.settings import settings

logger = logging.getLogger(__name__)

# 降级链：按顺序尝试
FALLBACK_CHAIN: list[str] = [
    settings.supervisor_model,
    "gpt-4o",
    "gpt-4o-mini",
    "claude-sonnet-4-6",
]


def try_with_fallback(
    invoke_fn,
    max_attempts: int = 3,
    fallback_models: Optional[list[str]] = None,
):
    """
    执行 LLM 调用，失败时自动降级到下一个模型重试。
    invoke_fn: 接受 model_name 参数的可调用对象
    """
    models = fallback_models or FALLBACK_CHAIN
    models = models[:max_attempts]

    last_error = None
    for i, model_name in enumerate(models):
        try:
            logger.info(f"[Fallback] 尝试模型 {i + 1}/{len(models)}: {model_name}")
            return invoke_fn(model_name)
        except Exception as e:
            last_error = e
            logger.warning(f"[Fallback] {model_name} 失败: {e}")
            continue

    raise RuntimeError(f"所有 {len(models)} 个备用模型均失败，最后错误: {last_error}")
