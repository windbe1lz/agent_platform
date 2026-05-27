"""
knowledge/embeddings.py
嵌入模型管理 —— 统一接口，支持 OpenAI / 本地模型。
"""
from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)


class EmbeddingService:
    """嵌入向量生成服务"""

    def __init__(self, model: str = "text-embedding-3-small"):
        self.model = model
        self._client = None

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI
            from config.settings import settings
            self._client = OpenAI(
                api_key=settings.openai_api_key,
                base_url=settings.openai_base_url,
            )
        return self._client

    def embed(self, texts: list[str]) -> list[list[float]]:
        """批量文本转向量"""
        client = self._get_client()
        response = client.embeddings.create(model=self.model, input=texts)
        return [item.embedding for item in response.data]

    def embed_single(self, text: str) -> list[float]:
        """单条文本转向量"""
        return self.embed([text])[0]
