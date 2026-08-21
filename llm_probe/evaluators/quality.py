from __future__ import annotations

from llm_probe.evaluators.registry import registry, result, verdict
from llm_probe.models import Probe, ProbeRun


@registry.register("quality_exact")
def eval_quality_exact(runs: list[ProbeRun], probe: Probe) -> float:
    expected = probe.expected
    if expected is None:
        return result(0.0, verdict(False, "probe.expected 未设置"))
    reasons: list[str] = []
    scores: list[float] = []
    for run in runs:
        if run.status != "success" or not run.output:
            scores.append(0.0)
            reasons.append(verdict(False, f"请求失败或输出为空: {run.error or ''}".strip()))
            continue
        text = run.output.strip()
        ok = str(expected).lower() == text.lower()
        scores.append(1.0 if ok else 0.0)
        reasons.append(verdict(ok, f"输出 '{text}' {'等于' if ok else '不等于'} 预期 '{expected}'"))
    avg = sum(scores) / len(scores) if scores else 0.0
    return result(avg, reasons)


@registry.register("quality_fuzzy")
def eval_quality_fuzzy(runs: list[ProbeRun], probe: Probe) -> float:
    expected = probe.expected
    if expected is None:
        return result(0.0, verdict(False, "probe.expected 未设置"))
    reasons: list[str] = []
    scores: list[float] = []
    for run in runs:
        if run.status != "success" or not run.output:
            scores.append(0.0)
            reasons.append(verdict(False, f"请求失败或输出为空: {run.error or ''}".strip()))
            continue
        text = run.output.lower()
        ok = str(expected).lower() in text
        scores.append(1.0 if ok else 0.0)
        reasons.append(verdict(ok, f"输出 {'包含' if ok else '不包含'} 预期 '{expected}'"))
    avg = sum(scores) / len(scores) if scores else 0.0
    return result(avg, reasons)
