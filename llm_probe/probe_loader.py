from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from jinja2 import Template

from llm_probe.models import Probe


class ProbeLoader:
    def __init__(self, variables: dict[str, Any] | None = None):
        self.variables = variables or {}

    def load_file(self, path: str | Path) -> list[Probe]:
        path = Path(path)
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        probes: list[Probe] = []
        for item in raw.get("probes", []):
            rendered = self._render(item)
            probes.append(Probe(**rendered))
        return probes

    def _render(self, obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: self._render(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self._render(v) for v in obj]
        if isinstance(obj, str):
            return Template(obj).render(self.variables)
        return obj
