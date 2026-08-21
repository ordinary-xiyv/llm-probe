from __future__ import annotations

from llm_probe.evaluators.registry import EvalResult, registry, result, verdict
from llm_probe.models import Probe, ProbeRun


def _eval_network_stream(runs: list[ProbeRun], probe: Probe) -> EvalResult:
    """统一验证流式请求成功、有输出且收到流式事件。"""
    reasons: list[str] = []
    scores: list[float] = []
    for run in runs:
        if run.status != "success":
            scores.append(0.0)
            reasons.append(verdict(False, f"请求失败: {run.error or 'unknown'}"))
            continue
        if not run.output:
            scores.append(0.0)
            reasons.append(verdict(False, "流式输出为空"))
            continue
        if run.stream_events <= 0:
            scores.append(0.0)
            reasons.append(verdict(False, "未收到流式事件"))
            continue
        scores.append(1.0)
        reasons.append(
            verdict(True, f"流式请求成功，输出 {len(run.output)} 字符，收到 {run.stream_events} 个事件")
        )
    avg = sum(scores) / len(scores) if scores else 0.0
    return result(avg, reasons)


@registry.register("network_stream_basic")
def eval_network_stream_basic(runs: list[ProbeRun], probe: Probe) -> EvalResult:
    """验证短提示流式请求成功并产生流式事件，用于网络延迟/首包指标。"""
    return _eval_network_stream(runs, probe)


@registry.register("network_stream_throughput")
def eval_network_stream_throughput(runs: list[ProbeRun], probe: Probe) -> EvalResult:
    """验证流式请求成功并产生流式事件，用于网络吞吐指标。"""
    return _eval_network_stream(runs, probe)


@registry.register("network_stream")
def eval_network_stream(runs: list[ProbeRun], probe: Probe) -> EvalResult:
    """统一流式网络探测判定函数。"""
    return _eval_network_stream(runs, probe)
