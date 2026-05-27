"""
config/settings.py
统一配置管理，使用 pydantic-settings 读取环境变量 / .env 文件。
"""
from __future__ import annotations

from typing import Optional
from pydantic_settings import BaseSettings
from sqlalchemy import true


class Settings(BaseSettings):
    # ── 应用 ──────────────────────────────────────────────────────────────────
    app_name: str = "智能问数多智能体平台"
    debug: bool = True
    log_level: str = "INFO"

    # ── LLM ──────────────────────────────────────────────────────────────────
    openai_api_key: str = ""
    openai_base_url: str = "http://192.168.111.213:9000/v1"

    supervisor_model: str = "qwen3-30b-instruct"         # Supervisor 用强模型
    agent_model: str = "qwen3-30b-instruct"         # 普通 Agent 用轻量模型
    max_concurrent_llm_calls: int = 10       # LLM 最大并发调用数

    # ── 认证 ──────────────────────────────────────────────────────────────────
    api_keys: list[str] = []                 # API Key 白名单
    jwt_secret: str = ""                     # JWT 签名密钥

    # ── 限流 ──────────────────────────────────────────────────────────────────
    rate_limit_rps: float = 10.0             # 每秒请求数
    rate_limit_burst: int = 20               # 突发容量

    # ── CORS ──────────────────────────────────────────────────────────────────
    cors_origins: list[str] = ["*"]          # 允许的前端域名

    # ── 存储 ──────────────────────────────────────────────────────────────────
    mysql_uri: str = "mysql+pymysql://localhost:123456@localhost:3306/agent_platform"                   # mysql+pymysql://user:pass@host/db
    redis_url: str = "redis://192.168.110.219:6379/0"                      # redis://host:port/db

    # ── 追踪 ──────────────────────────────────────────────────────────────────
    langsmith_api_key: Optional[str] = None
    otel_endpoint: Optional[str] = None

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
