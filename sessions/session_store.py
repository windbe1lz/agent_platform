"""
sessions/session_store.py
会话持久化 —— 独立于 LangGraph thread 的用户会话管理。
"""
from __future__ import annotations

import json
import logging
import time
from typing import Any, Optional

logger = logging.getLogger(__name__)


class SessionStore:
    """
    用户会话管理。
    生产环境替换为 Redis 实现。
    """

    def __init__(self, backend: str = "memory"):
        self.backend = backend
        self._store: dict[str, dict] = {}
        self._ttl: dict[str, float] = {}
        self._redis = None

        if backend == "redis":
            self._init_redis()

    def _init_redis(self):
        try:
            import redis
            from config.settings import settings
            self._redis = redis.Redis.from_url(settings.redis_url)
            self._redis.ping()
        except Exception as e:
            logger.warning(f"Redis 连接失败，回退到内存模式: {e}")
            self.backend = "memory"

    def create(self, user_id: str, metadata: Optional[dict] = None) -> str:
        """创建新会话，返回 session_id"""
        import uuid
        session_id = str(uuid.uuid4())

        session = {
            "session_id": session_id,
            "user_id": user_id,
            "created_at": time.time(),
            "thread_ids": [],      # 关联的 LangGraph thread_id
            "metadata": metadata or {},
        }

        if self.backend == "redis" and self._redis:
            self._redis.setex(
                f"session:{session_id}",
                86400 * 7,  # 7 天过期
                json.dumps(session),
            )
        else:
            self._store[session_id] = session
            self._ttl[session_id] = time.time() + 86400 * 7

        return session_id

    def get(self, session_id: str) -> Optional[dict]:
        """获取会话"""
        if self.backend == "redis" and self._redis:
            data = self._redis.get(f"session:{session_id}")
            return json.loads(data) if data else None

        expires = self._ttl.get(session_id, 0)
        if time.time() > expires:
            self._store.pop(session_id, None)
            return None
        return self._store.get(session_id)

    def add_thread(self, session_id: str, thread_id: str):
        """关联 LangGraph thread_id 到会话"""
        session = self.get(session_id)
        if session:
            if thread_id not in session["thread_ids"]:
                session["thread_ids"].append(thread_id)
            self._save(session_id, session)

    def _save(self, session_id: str, session: dict):
        if self.backend == "redis" and self._redis:
            self._redis.setex(
                f"session:{session_id}",
                86400 * 7,
                json.dumps(session),
            )
        else:
            self._store[session_id] = session


# 全局单例
session_store = SessionStore()
