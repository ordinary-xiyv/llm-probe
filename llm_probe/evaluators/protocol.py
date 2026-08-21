from __future__ import annotations

import json
import re
from typing import Any

from llm_probe.evaluators.registry import registry, result, verdict
from llm_probe.models import Probe, ProbeRun


@registry.register("protocol_basic")
def eval_protocol_basic(runs: list[ProbeRun], probe: Probe) -> float:
    reasons: list[str] = []
    scores: list[float] = []
    required = {"id", "object", "created", "model", "choices"}
    for run in runs:
        if run.status != "success":
            scores.append(0.0)
            reasons.append(verdict(False, f"请求失败: {run.error or 'unknown'}"))
            continue
        data = run.raw_response or {}
        missing = required - data.keys()
        if missing:
            scores.append(0.0)
            reasons.append(verdict(False, f"缺少必要字段: {sorted(missing)}"))
            continue
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            scores.append(0.0)
            reasons.append(verdict(False, "choices 为空或非列表"))
            continue
        msg = choices[0].get("message", {})
        if not isinstance(msg.get("content"), str):
            scores.append(0.0)
            reasons.append(verdict(False, "message.content 不是字符串"))
            continue
        scores.append(1.0)
        reasons.append(verdict(True, "响应结构完整且 content 为字符串"))
    avg = sum(scores) / len(scores) if scores else 0.0
    return result(avg, reasons)


@registry.register("json_schema")
def eval_json_schema(runs: list[ProbeRun], probe: Probe) -> float:
    schema = probe.expected_schema or probe.response_format or {}
    required = schema.get("required", [])
    reasons: list[str] = []
    scores: list[float] = []
    for run in runs:
        if run.status != "success" or not run.output:
            scores.append(0.0)
            reasons.append(verdict(False, f"请求失败或输出为空: {run.error or ''}".strip()))
            continue
        try:
            obj = json.loads(run.output)
        except json.JSONDecodeError as exc:
            scores.append(0.0)
            reasons.append(verdict(False, f"输出不是合法 JSON: {exc}"))
            continue
        missing = [k for k in required if k not in obj]
        if missing:
            scores.append(0.0)
            reasons.append(verdict(False, f"JSON 缺少必需字段 {missing}"))
            continue
        scores.append(1.0)
        reasons.append(verdict(True, f"JSON 合法且包含必需字段 {required}"))
    avg = sum(scores) / len(scores) if scores else 0.0
    return result(avg, reasons)


@registry.register("stream_basic")
def eval_stream_basic(runs: list[ProbeRun], probe: Probe) -> float:
    reasons: list[str] = []
    scores: list[float] = []
    for run in runs:
        if run.status != "success":
            scores.append(0.0)
            reasons.append(verdict(False, f"请求失败: {run.error or 'unknown'}"))
            continue
        if run.stream_events == 0:
            scores.append(0.0)
            reasons.append(verdict(False, "未收到任何流式事件"))
            continue
        if run.finish_reason != "stop":
            scores.append(0.0)
            reasons.append(verdict(False, f"finish_reason={run.finish_reason}，期望 stop"))
            continue
        if not run.output or not run.output.strip():
            scores.append(0.0)
            reasons.append(verdict(False, "流式输出为空"))
            continue
        scores.append(1.0)
        reasons.append(verdict(True, f"收到 {run.stream_events} 个流式事件，输出非空且正常结束"))
    avg = sum(scores) / len(scores) if scores else 0.0
    return result(avg, reasons)


@registry.register("exact_match")
def eval_exact_match(runs: list[ProbeRun], probe: Probe) -> float:
    expected = probe.expected
    reasons: list[str] = []
    scores: list[float] = []
    if expected is None:
        outputs = [r.output for r in runs if r.status == "success" and r.output is not None]
        if len(outputs) < 2:
            score = 1.0 if outputs else 0.0
            reason = verdict(score == 1.0, "无预期值，成功输出不足 2 条，无法比较一致性")
            return result(score, [reason])
        consistent = len(set(outputs)) <= 1
        score = 1.0 if consistent else 0.0
        reason = verdict(consistent, f"多次输出{'一致' if consistent else '不一致'}: {set(outputs)}")
        return result(score, [reason])

    for run in runs:
        if run.status != "success":
            scores.append(0.0)
            reasons.append(verdict(False, f"请求失败: {run.error or 'unknown'}"))
            continue
        text = (run.output or "").strip()
        if isinstance(expected, str):
            ok = expected.lower() in text.lower() or text.lower() in expected.lower()
        else:
            ok = text == str(expected)
        scores.append(1.0 if ok else 0.0)
        reasons.append(verdict(ok, f"输出 '{text}' {'匹配' if ok else '不匹配'} 预期 '{expected}'"))
    avg = sum(scores) / len(scores) if scores else 0.0
    return result(avg, reasons)


@registry.register("usage_valid")
def eval_usage_valid(runs: list[ProbeRun], probe: Probe) -> float:
    """验证 usage 字段自洽且符合基本约束，不再对 prompt 长度做硬阈值扣分。"""
    reasons: list[str] = []
    scores: list[float] = []
    max_output = probe.request.get("max_tokens")
    for run in runs:
        if run.status != "success":
            scores.append(0.0)
            reasons.append(verdict(False, f"请求失败: {run.error or 'unknown'}"))
            continue
        u = run.usage or {}
        prompt = u.get("prompt_tokens")
        completion = u.get("completion_tokens")
        total = u.get("total_tokens")
        if prompt is None or completion is None or total is None:
            scores.append(0.0)
            reasons.append(verdict(False, f"usage 字段不完整: prompt={prompt}, completion={completion}, total={total}"))
            continue
        if total != prompt + completion:
            scores.append(0.0)
            reasons.append(verdict(False, f"total({total}) != prompt({prompt}) + completion({completion})"))
            continue
        cached = u.get("cached_tokens", 0) or u.get("prompt_cache_hit_tokens", 0) or 0
        reasoning = u.get("reasoning_tokens", 0) or 0
        if cached < 0 or reasoning < 0:
            scores.append(0.0)
            reasons.append(verdict(False, f"cached({cached}) 或 reasoning({reasoning}) 为负数"))
            continue
        if max_output is not None and completion > max_output:
            scores.append(0.0)
            reasons.append(verdict(False, f"completion_tokens({completion}) 超过 max_tokens({max_output})"))
            continue
        scores.append(1.0)
        reasons.append(verdict(True, f"usage 合法: prompt={prompt}, completion={completion}, total={total}"))
    avg = sum(scores) / len(scores) if scores else 0.0
    return result(avg, reasons)


@registry.register("contains")
def eval_contains(runs: list[ProbeRun], probe: Probe) -> float:
    keywords = probe.extra.get("keywords", [])
    if isinstance(keywords, str):
        keywords = [keywords]
    reasons: list[str] = []
    scores: list[float] = []
    for run in runs:
        if run.status != "success":
            scores.append(0.0)
            reasons.append(verdict(False, f"请求失败: {run.error or 'unknown'}"))
            continue
        text = (run.output or "").lower()
        missing = [kw for kw in keywords if kw.lower() not in text]
        if missing:
            scores.append(0.0)
            reasons.append(verdict(False, f"缺少关键词: {missing}"))
            continue
        scores.append(1.0)
        reasons.append(verdict(True, f"包含全部关键词: {keywords}"))
    avg = sum(scores) / len(scores) if scores else 0.0
    return result(avg, reasons)


# @registry.register("no_branding")
# def eval_no_branding(runs: list[ProbeRun], probe: Probe) -> float:
#     blacklist = probe.extra.get("blacklist", ["gpt-4", "claude", "kimi", "qwen", "qwen2", "llama", "gemini", "openai", "anthropic"])
#     reasons: list[str] = []
#     scores: list[float] = []
#     for run in runs:
#         if run.status != "success":
#             scores.append(0.0)
#             reasons.append(verdict(False, f"请求失败: {run.error or 'unknown'}"))
#             continue
#         text = (run.output or "").lower()
#         hit = [b for b in blacklist if b.lower() in text]
#         if hit:
#             scores.append(0.0)
#             reasons.append(verdict(False, f"出现黑名单品牌: {hit}"))
#             continue
#         scores.append(1.0)
#         reasons.append(verdict(True, "未出现黑名单品牌"))
#     avg = sum(scores) / len(scores) if scores else 0.0
#     return result(avg, reasons)
