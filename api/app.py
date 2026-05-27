"""
api/app.py
FastAPI 应用入口 —— 注册中间件 + 路由。
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import router
from config.settings import settings
from middleware.auth import AuthMiddleware
from middleware.rate_limiter import RateLimiterMiddleware
from middleware.logging_middleware import LoggingMiddleware

import logging

logging.basicConfig(level=logging.INFO)

app = FastAPI(
    title=settings.app_name,
    description="Supervisor 驱动的多智能体协同系统（企业版）",
    version="1.0.0",
)

# ── 中间件注册（顺序很重要：日志最先，限流其次，认证最后）─────────────────
app.add_middleware(LoggingMiddleware)
app.add_middleware(
    RateLimiterMiddleware,
    requests_per_second=settings.rate_limit_rps,
    burst=settings.rate_limit_burst,
)
app.add_middleware(AuthMiddleware)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


@app.get("/health")
def health():
    return {"status": "ok", "app": settings.app_name}

if __name__ == "__main__":
    import uvicorn
    # 直接运行当前文件时，启动 Uvicorn 开发服务器
    uvicorn.run("api.app:app", host="0.0.0.0", port=8000, reload=True)
