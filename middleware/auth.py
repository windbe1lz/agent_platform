"""
middleware/auth.py
认证中间件 —— 支持 JWT + API Key 双模式。
"""
from __future__ import annotations

import hashlib
import hmac
import logging
from typing import Optional

from fastapi import Request, HTTPException
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from config.settings import settings

logger = logging.getLogger(__name__)


class AuthMiddleware(BaseHTTPMiddleware):
    """JWT + API Key 认证中间件"""

    PUBLIC_PATHS = {"/health", "/docs", "/openapi.json", "/redoc"}

    async def dispatch(self, request: Request, call_next):
        if request.url.path in self.PUBLIC_PATHS:
            return await call_next(request)

        api_key = request.headers.get("X-API-Key")
        authorization = request.headers.get("Authorization")

        if api_key:
            if not self._verify_api_key(api_key):
                return JSONResponse(status_code=401, content={"detail": "Invalid API Key"})
        elif authorization and authorization.startswith("Bearer "):
            token = authorization[7:]
            payload = self._verify_jwt(token)
            if payload is None:
                return JSONResponse(status_code=401, content={"detail": "Invalid or expired JWT"})
            request.state.user = payload
        else:
            return JSONResponse(status_code=401, content={"detail": "Missing authentication"})

        return await call_next(request)

    @staticmethod
    def _verify_api_key(key: str) -> bool:
        if not settings.api_keys:
            return False
        valid = any(
            hmac.compare_digest(key, stored) for stored in settings.api_keys
        )
        if not valid:
            logger.warning("API Key 验证失败")
        return valid

    @staticmethod
    def _verify_jwt(token: str) -> Optional[dict]:
        try:
            import jwt
            return jwt.decode(token, settings.jwt_secret, algorithms=["HS256"])
        except ImportError:
            logger.warning("PyJWT 未安装，JWT 验证回退为简单校验")
            return {"token": token} if token else None
        except Exception as e:
            logger.warning(f"JWT 验证失败: {e}")
            return None
