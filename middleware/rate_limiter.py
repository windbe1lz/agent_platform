"""
middleware/rate_limiter.py
令牌桶限流中间件 —— 支持用户级 + IP 级限流。
"""
from __future__ import annotations

import logging
import time
from collections import defaultdict
from threading import Lock

from fastapi import Request, HTTPException
from starlette.middleware.base import BaseHTTPMiddleware

logger = logging.getLogger(__name__)


class TokenBucket:
    """简单的令牌桶实现"""

    def __init__(self, rate: float, capacity: int):
        self.rate = rate          # 令牌填充速率（个/秒）
        self.capacity = capacity  # 桶容量
        self.tokens = float(capacity)
        self.last_refill = time.monotonic()
        self.lock = Lock()

    def consume(self, tokens: int = 1) -> bool:
        with self.lock:
            now = time.monotonic()
            elapsed = now - self.last_refill
            self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)
            self.last_refill = now
            if self.tokens >= tokens:
                self.tokens -= tokens
                return True
            return False


class RateLimiterMiddleware(BaseHTTPMiddleware):
    """
    基于令牌桶的分布式限流（内存版，生产换 Redis）。
    """

    def __init__(self, app, requests_per_second: float = 10, burst: int = 20):
        super().__init__(app)
        self.default_rate = requests_per_second
        self.default_burst = burst
        self._buckets: dict[str, TokenBucket] = {}
        self._lock = Lock()

    async def dispatch(self, request: Request, call_next):
        # 跳过健康检查等路径
        if request.url.path in {"/health", "/docs", "/openapi.json"}:
            return await call_next(request)

        # 用户标识：优先用 user_id，其次 IP
        user_id = getattr(request.state, "user", {}).get("sub", None)
        client_ip = request.client.host if request.client else "unknown"
        bucket_key = user_id or client_ip

        bucket = self._get_bucket(bucket_key)
        if not bucket.consume():
            logger.warning(f"[RateLimit] {bucket_key} 触发限流")
            raise HTTPException(status_code=429, detail="请求过于频繁，请稍后再试")

        return await call_next(request)

    def _get_bucket(self, key: str) -> TokenBucket:
        if key not in self._buckets:
            with self._lock:
                if key not in self._buckets:
                    self._buckets[key] = TokenBucket(
                        rate=self.default_rate,
                        capacity=self.default_burst,
                    )
        return self._buckets[key]
