from __future__ import annotations

import sys
from pathlib import Path


def package_dir() -> Path:
    """返回 llm_probe 包根目录，兼容 PyInstaller 单文件模式。"""
    if getattr(sys, "frozen", False):
        # PyInstaller 会把数据文件放在 sys._MEIPASS/llm_probe 下
        return Path(sys._MEIPASS) / "llm_probe"
    return Path(__file__).parent


def probes_dir() -> Path:
    return package_dir() / "probes"


def templates_dir() -> Path:
    return package_dir() / "templates"
