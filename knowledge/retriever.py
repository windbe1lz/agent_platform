"""
knowledge/retriever.py
检索增强（RAG）—— 从知识库检索相关文档注入 Agent 上下文。
"""
from __future__ import annotations

import logging
from typing import Optional

from knowledge.embeddings import EmbeddingService
from knowledge.vector_store import VectorStore

logger = logging.getLogger(__name__)


class Retriever:
    """RAG 检索器，为 Agent 提供知识库查询能力"""

    def __init__(
        self,
        vector_store: Optional[VectorStore] = None,
        embedding: Optional[EmbeddingService] = None,
    ):
        self.vector_store = vector_store or VectorStore()
        self.embedding = embedding or EmbeddingService()

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        collection: str = "default",
    ) -> list[dict]:
        """
        根据用户查询检索相关文档片段。
        返回: [{"content": "...", "score": 0.95}, ...]
        """
        query_vector = self.embedding.embed_single(query)
        results = self.vector_store.search(
            query_vector=query_vector,
            top_k=top_k,
            collection=collection,
        )
        return results

    def retrieve_as_context(self, query: str, top_k: int = 5) -> str:
        """检索结果格式化为上下文字符串，直接注入 Agent prompt"""
        docs = self.retrieve(query, top_k=top_k)
        if not docs:
            return "（未找到相关文档）"

        lines = ["【知识库检索结果】"]
        for i, doc in enumerate(docs, 1):
            content = doc.get("content", doc.get("document", ""))
            score = doc.get("score", 0)
            lines.append(f"{i}. [相关度: {score:.2f}] {content[:500]}")
        return "\n".join(lines)
