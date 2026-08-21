from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape
from jinja2.utils import htmlsafe_json_dumps

from llm_probe.models import Report
from llm_probe.resources import templates_dir


def _json_dumps_with_chinese(obj: Any, **kwargs: Any) -> str:
    """json.dumps 的 wrapper，保留非 ASCII 字符（如中文），同时仍由 htmlsafe_json_dumps 做 HTML 安全转义。"""
    return json.dumps(obj, ensure_ascii=False, **kwargs)


class Reporter:
    def __init__(self, output_dir: str | Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        # 优先从包内加载模板，便于 PyInstaller 打包
        loader = FileSystemLoader(str(templates_dir()))
        self.env = Environment(
            loader=loader,
            autoescape=select_autoescape(["html", "xml"]),
        )
        self.env.filters["tojson_cn"] = lambda value, indent=2: htmlsafe_json_dumps(
            value, dumps=_json_dumps_with_chinese, indent=indent
        )

    def write_json(self, report: Report) -> Path:
        path = self.output_dir / "report.json"
        path.write_text(report.model_dump_json(indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    def write_md(self, report: Report) -> Path:
        tmpl = self.env.get_template("report.md.j2")
        path = self.output_dir / "report.md"
        path.write_text(tmpl.render(report=report), encoding="utf-8")
        return path

    def write_html(self, report: Report) -> Path:
        tmpl = self.env.get_template("report.html.j2")
        path = self.output_dir / "report.html"
        path.write_text(tmpl.render(report=report), encoding="utf-8")
        return path

    def write(self, report: Report, formats: list[str]) -> dict[str, Path]:
        paths: dict[str, Path] = {}
        for fmt in formats:
            writer = getattr(self, f"write_{fmt}", None)
            if writer:
                paths[fmt] = writer(report)
        return paths
