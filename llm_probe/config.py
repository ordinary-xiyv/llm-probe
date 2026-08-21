from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

from llm_probe.models import EndpointConfig, PricingConfig, RunConfig


def _expand_env(obj: Any) -> Any:
    """递归展开字符串中的 ${VAR} / $VAR 环境变量。"""
    if isinstance(obj, dict):
        return {k: _expand_env(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand_env(v) for v in obj]
    if isinstance(obj, str):
        return os.path.expandvars(obj)
    return obj


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw is None:
        raise ValueError(f"配置文件为空: {path}")
    return _expand_env(raw)


def load_endpoint(cfg: dict[str, Any]) -> EndpointConfig:
    return EndpointConfig(**cfg["endpoint"])


def load_run(cfg: dict[str, Any]) -> RunConfig:
    return RunConfig(**cfg.get("run", {}))


def load_pricing(cfg: dict[str, Any]) -> PricingConfig:
    return PricingConfig(**cfg.get("pricing", {}))
