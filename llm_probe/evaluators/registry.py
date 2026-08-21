from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from llm_probe.models import Probe, ProbeRun


@dataclass
class EvalResult:
    """评分结果，兼容 float 以便旧测试和聚合逻辑无需修改。"""

    score: float
    reasons: list[str]

    def __float__(self) -> float:
        return float(self.score)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, EvalResult):
            return self.score == other.score
        return self.score == other

    def __hash__(self) -> int:
        return hash(self.score)

    def __lt__(self, other: object) -> bool:
        if isinstance(other, EvalResult):
            return self.score < other.score
        return self.score < other

    def __le__(self, other: object) -> bool:
        if isinstance(other, EvalResult):
            return self.score <= other.score
        return self.score <= other

    def __gt__(self, other: object) -> bool:
        if isinstance(other, EvalResult):
            return self.score > other.score
        return self.score > other

    def __ge__(self, other: object) -> bool:
        if isinstance(other, EvalResult):
            return self.score >= other.score
        return self.score >= other


def verdict(passed: bool, text: str) -> str:
    """为单条判定原因添加 [通过]/[未通过] 标记。"""
    marker = "[通过]" if passed else "[未通过]"
    return f"{marker} {text}"


def result(score: float, reasons: str | list[str]) -> EvalResult:
    """构造 EvalResult，reasons 可以是单条字符串或多条字符串列表。"""
    if isinstance(reasons, str):
        reasons = [reasons]
    return EvalResult(float(score), list(reasons))


Evaluator = Callable[[list[ProbeRun], Probe], EvalResult]


class EvaluatorRegistry:
    def __init__(self):
        self._evaluators: dict[str, Evaluator] = {}

    def register(self, name: str) -> Callable[[Evaluator], Evaluator]:
        def decorator(fn: Evaluator) -> Evaluator:
            self._evaluators[name] = fn
            return fn

        return decorator

    def get(self, name: str) -> Evaluator:
        if name not in self._evaluators:
            raise KeyError(f"未注册的 evaluator: {name}")
        return self._evaluators[name]

    def names(self) -> list[str]:
        return sorted(self._evaluators.keys())


registry = EvaluatorRegistry()


def run_score(runs: list[ProbeRun], probe: Probe, fn: Callable[[ProbeRun, Probe], float]) -> float:
    """对非 Param 类探测逐个 run 评分后取平均。"""
    scores = [fn(run, probe) for run in runs]
    return sum(scores) / len(scores) if scores else 0.0


def success_outputs(runs: list[ProbeRun]) -> list[str]:
    return [r.output for r in runs if r.status == "success" and r.output is not None]
