from __future__ import annotations

from difflib import SequenceMatcher

from llm_probe.evaluators.registry import registry, result, verdict
from llm_probe.models import Probe, ProbeRun


# param_stability 进一步放宽：允许存在一个较低相似度的响应，用平均相似度 >= 0.8 判定
PARAM_STABILITY_SIMILARITY_THRESHOLD = 0.8


@registry.register("param_stability")
def eval_param_stability(runs: list[ProbeRun], probe: Probe) -> float:
    """验证相同参数下多次输出稳定一致（参数功能测试，非多样性）。"""
    outputs = [r.output for r in runs if r.status == "success" and r.output is not None]
    if len(outputs) < 2:
        return result(0.0, verdict(False, "成功 run 少于 2 次，无法评估稳定性"))
    sims = []
    for i in range(len(outputs)):
        for j in range(i + 1, len(outputs)):
            sims.append(SequenceMatcher(None, outputs[i], outputs[j]).ratio())
    avg_sim = sum(sims) / len(sims)
    consistent = avg_sim >= PARAM_STABILITY_SIMILARITY_THRESHOLD
    score = 1.0 if consistent else 0.0
    reason = verdict(
        consistent,
        f"多次输出平均相似度 {avg_sim:.2f}"
        f"{' >=' if consistent else ' <'} {PARAM_STABILITY_SIMILARITY_THRESHOLD}",
    )
    return result(score, reason)


@registry.register("param_max_tokens")
def eval_param_max_tokens(runs: list[ProbeRun], probe: Probe) -> float:
    max_tokens = probe.request.get("max_tokens")
    if max_tokens is None:
        return result(0.0, verdict(False, "probe.request 中未设置 max_tokens"))
    reasons: list[str] = []
    scores: list[float] = []
    for run in runs:
        if run.status != "success":
            scores.append(0.0)
            reasons.append(verdict(False, f"请求失败: {run.error or 'unknown'}"))
            continue
        completion = (run.usage or {}).get("completion_tokens", 0)
        ok = completion <= max_tokens
        scores.append(1.0 if ok else 0.0)
        reasons.append(verdict(ok, f"completion_tokens({completion}) {'<=' if ok else '>'} max_tokens({max_tokens})"))
    avg = sum(scores) / len(scores) if scores else 0.0
    return result(avg, reasons)


@registry.register("param_stop")
def eval_param_stop(runs: list[ProbeRun], probe: Probe) -> float:
    """验证 stop 参数能在指定停止词处中断生成，输出不含停止词且 finish_reason 为 stop。"""
    stop = probe.request.get("stop")
    if not stop:
        return result(0.0, verdict(False, "probe.request 中未设置 stop"))
    stop_list = [stop] if isinstance(stop, str) else list(stop)
    if not stop_list:
        return result(0.0, verdict(False, "stop 列表为空"))
    required = probe.extra.get("required", [])
    scores: list[float] = []
    reasons: list[str] = []
    for run in runs:
        if run.status != "success":
            scores.append(0.0)
            reasons.append(verdict(False, f"请求失败: {run.error or 'unknown'}"))
            continue
        text = run.output or ""
        hit = [s for s in stop_list if s in text]
        if hit:
            scores.append(0.0)
            reasons.append(verdict(False, f"输出仍包含 stop 词 {hit}"))
            continue
        missing = [r for r in required if r not in text]
        if missing:
            scores.append(0.0)
            reasons.append(verdict(False, f"输出缺少预期前置内容 {missing}"))
            continue
        if run.finish_reason is None:
            scores.append(1.0)
            reasons.append(verdict(True, "输出未包含 stop 词且包含预期内容（finish_reason 未返回）"))
        elif run.finish_reason == "stop":
            scores.append(1.0)
            reasons.append(verdict(True, "输出未包含 stop 词，finish_reason=stop"))
        else:
            scores.append(0.0)
            reasons.append(verdict(False, f"输出未包含 stop 词，但 finish_reason={run.finish_reason} 不是 stop"))
    return result(sum(scores) / len(scores), reasons)


@registry.register("param_expect_success")
def eval_param_expect_success(runs: list[ProbeRun], probe: Probe) -> float:
    """期望请求成功（用于验证合法但少见的参数，如 role=developer、content 为空等）。"""
    if not runs:
        return result(0.0, verdict(False, "无 run 记录"))
    scores: list[float] = []
    reasons: list[str] = []
    for run in runs:
        ok = run.status == "success"
        scores.append(1.0 if ok else 0.0)
        detail = f"状态={run.status}"
        if not ok:
            detail += f", 错误: {run.error or 'unknown'}"
        reasons.append(verdict(ok, detail))
    return result(sum(scores) / len(scores), reasons)


@registry.register("param_expect_error")
def eval_param_expect_error(runs: list[ProbeRun], probe: Probe) -> float:
    """期望请求失败（用于验证非法参数，如非法 role、content 类型错误等）。"""
    if not runs:
        return result(0.0, verdict(False, "无 run 记录"))
    scores: list[float] = []
    reasons: list[str] = []
    for run in runs:
        ok = run.status == "error"
        scores.append(1.0 if ok else 0.0)
        detail = f"状态={run.status}"
        if run.error:
            detail += f", 错误: {run.error[:120]}"
        reasons.append(verdict(ok, detail))
    return result(sum(scores) / len(scores), reasons)
