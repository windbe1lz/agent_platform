"""
knowledge/vector_store.py
向量数据库接入 —— 支持 Chroma（本地）和 Milvus（生产）。
"""
from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)


class VectorStore:
    """
    统一的向量存储接口。
    开发环境用 Chroma，生产环境用 Milvus / Pinecone。
    """

    def __init__(self, provider: str = "chroma", **kwargs):
        self.provider = provider
        self._store = None
        self._init_store(**kwargs)

    def _init_store(self, **kwargs):
        if self.provider == "chroma":
            import chromadb
            self._store = chromadb.PersistentClient(
                path=kwargs.get("chroma_path", "./chroma_data")
            )
        elif self.provider == "milvus":
            from pymilvus import connections
            connections.connect(
                host=kwargs.get("milvus_host", "localhost"),
                port=kwargs.get("milvus_port", "19530"),
            )
        else:
            raise ValueError(f"不支持的向量数据库: {self.provider}")

    def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
        collection: str = "default",
    ) -> list[dict]:
        """向量相似度搜索"""
        if self.provider == "chroma":
            coll = self._store.get_or_create_collection(collection)
            results = coll.query(query_embeddings=[query_vector], n_results=top_k)
            return [
                {"id": id_, "score": score}
                for id_, score in zip(
                    results.get("ids", [[]])[0],
                    results.get("distances", [[]])[0],
                )
            ]
        return []

    def insert(
        self,
        vectors: list[list[float]],
        documents: list[str],
        metadatas: Optional[list[dict]] = None,
        collection: str = "default",
    ):
        """批量插入向量"""
        if self.provider == "chroma":
            import uuid
            coll = self._store.get_or_create_collection(collection)
            coll.add(
                ids=[str(uuid.uuid4()) for _ in documents],
                embeddings=vectors,
                documents=documents,
                metadatas=metadatas or [{}] * len(documents),
            )
