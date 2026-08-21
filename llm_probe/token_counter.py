from __future__ import annotations

import re
from typing import Any


def estimate_tokens(text: str) -> int:
    """粗略估算 token 数（未安装 tiktoken 时的兜底）。"""
    if not text:
        return 0
    # 中文字符按约 1.5 字符/token，其他空白分隔按约 4 字符/token
    chars = len(text)
    cn = len(re.findall(r"[\u4e00-\u9fff]", text))
    other = chars - cn
    return max(1, round(cn / 1.5 + other / 4))


def usage_tokens(usage: dict[str, Any] | None, fallback_text: str = "") -> dict[str, int]:
    """从 usage 字段提取 token，缺失时使用 fallback_text 估算。"""
    if usage:
        cached = int(usage.get("cached_tokens", 0) or usage.get("prompt_cache_hit_tokens", 0) or 0)
        prompt_details = usage.get("prompt_tokens_details")
        if isinstance(prompt_details, dict):
            cached = int(prompt_details.get("cached_tokens", 0) or cached)
        return {
            "input": int(usage.get("prompt_tokens", 0)),
            "output": int(usage.get("completion_tokens", 0)),
            "cached": cached,
            "cache_creation": int(usage.get("cache_creation_tokens", 0) or usage.get("prompt_cache_miss_tokens", 0) or 0),
        }
    return {
        "input": estimate_tokens(fallback_text),
        "output": 0,
        "cached": 0,
        "cache_creation": 0,
    }
