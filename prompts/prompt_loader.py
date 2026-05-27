"""
prompts/prompt_loader.py
Prompt 模板加载器 —— 支持 YAML 文件管理 prompt 版本。
生产环境换 prompt 不需要改代码、不需要重新部署。
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import yaml

logger = logging.getLogger(__name__)

_PROMPT_DIR = Path(__file__).parent / "templates"
_cache: dict[str, str] = {}


def load_prompt(name: str, version: Optional[str] = None) -> str:
    """
    加载指定名称和版本的 prompt 模板。
    从 YAML 文件中读取，支持模板变量替换。
    示例: load_prompt("supervisor", version="v1")
    支持层级访问: load_prompt("agents.document_parser", version="v1")
    """
    cache_key = f"{name}:{version or 'latest'}"
    if cache_key in _cache:
        return _cache[cache_key]

    parts = name.split(".")
    base_file = parts[0]
    file_path = _PROMPT_DIR / f"{base_file}.yaml"
    if not file_path.exists():
        raise FileNotFoundError(f"Prompt 模板不存在: {file_path}")

    with open(file_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    # 如果有多个部分，例如 agents.document_parser
    for part in parts[1:]:
        if part in data:
            data = data[part]
        else:
            raise KeyError(f"Prompt 层级不存在: {part} (in {name})")

    if version and version in data.get("versions", {}):
        prompt = data["versions"][version]
    else:
        versions = data.get("versions", {})
        if not versions:
            raise ValueError(f"Prompt {name} 没有版本定义")
        
        # 尝试使用 current 版本
        current = data.get("current")
        if current and current in versions:
            prompt = versions[current]
        else:
            latest = list(versions.keys())[-1]
            prompt = versions[latest]

    _cache[cache_key] = prompt
    return prompt


def reload_prompts():
    """清除缓存，重新加载所有 prompt"""
    _cache.clear()
    logger.info("Prompt 缓存已清除")
