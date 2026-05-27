"""
sessions/conversation_history.py
多轮对话上下文管理 —— 自动裁剪过长的历史消息。
"""
from __future__ import annotations

import logging
from typing import Optional

from state.agent_state import ChatMessage

logger = logging.getLogger(__name__)

# 默认保留的消息数量
DEFAULT_MAX_MESSAGES = 20
# 默认保留的总 token 估算上限（1 token ≈ 4 字符）
DEFAULT_MAX_TOKENS = 8000


class ConversationHistory:
    """对话历史管理器，负责裁剪和摘要"""

    def __init__(
        self,
        max_messages: int = DEFAULT_MAX_MESSAGES,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ):
        self.max_messages = max_messages
        self.max_tokens = max_tokens

    def trim(self, messages: list[ChatMessage]) -> list[ChatMessage]:
        """
        裁剪消息列表，确保不超过限制。
        策略：保留最近的 N 条，但始终保留 SystemMessage。
        """
        if len(messages) <= self.max_messages:
            return messages

        # 保留首条（通常是 system prompt） + 最近 (max_messages - 1) 条
        system_msgs = [m for m in messages if m.role == "system"]
        other_msgs = [m for m in messages if m.role != "system"]

        kept = system_msgs + other_msgs[-(self.max_messages - len(system_msgs)):]

        # Token 级别的裁剪
        total_chars = sum(len(m.content) for m in kept)
        estimated_tokens = total_chars // 4

        if estimated_tokens > self.max_tokens:
            while len(kept) > 2 and (sum(len(m.content) for m in kept) // 4 > self.max_tokens):
                # 从中间移除消息（保留首尾）
                kept.pop(len(kept) // 2)

        return kept

    def summarize(self, messages: list[ChatMessage]) -> Optional[str]:
        """
        对过长的历史生成摘要（可在此接入 LLM 做自动摘要）。
        当前返回 None 表示不需要摘要。
        """
        if len(messages) <= self.max_messages:
            return None

        old_messages = messages[:-self.max_messages]
        topics = set()
        for m in old_messages:
            if m.role == "user":
                # 粗略提取主题词
                words = m.content[:50].split()
                topics.add(" ".join(words[:3]))

        return f"历史对话涉及主题: {', '.join(topics)}" if topics else None
