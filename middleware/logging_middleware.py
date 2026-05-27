"""
middleware/logging_middleware.py
请求日志中间件 —— trace_id 注入 + 请求耗时统计。
"""
from __future__ import annotations

import logging
import time
import uuid

from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware

logger = logging.getLogger("api.request")


class LoggingMiddleware(BaseHTTPMiddleware):
    """为每个请求注入 trace_id 并记录请求耗时"""

    async def dispatch(self, request: Request, call_next):
        trace_id = request.headers.get("X-Trace-ID") or str(uuid.uuid4())[:8]
        request.state.trace_id = trace_id

        start = time.monotonic()
        response = await call_next(request)
        elapsed_ms = (time.monotonic() - start) * 1000

        logger.info(
            f"[{trace_id}] {request.method} {request.url.path} "
            f"→ {response.status_code} ({elapsed_ms:.1f}ms)"
        )

        response.headers["X-Trace-ID"] = trace_id
        return response
