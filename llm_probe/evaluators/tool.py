from __future__ import annotations

import json
from typing import Any

from llm_probe.evaluators.registry import registry, result, verdict
from llm_probe.models import Probe, ProbeRun


def _tool_calls(run: ProbeRun) -> list[dict[str, Any]]:
    return run.tool_calls or []


def _arg_str(tc: dict[str, Any]) -> str:
    func = tc.get("function", {})
    args = func.get("arguments", "{}")
    if isinstance(args, dict):
        return json.dumps(args, ensure_ascii=False)
    return args


def _arg(tc: dict[str, Any], key: str) -> Any:
    args_raw = tc.get("function", {}).get("arguments", "{}")
    if isinstance(args_raw, dict):
        return args_raw.get(key)
    try:
        args = json.loads(args_raw)
        return args.get(key)
    except json.JSONDecodeError:
        return None


@registry.register("tool_weather")
def eval_tool_weather(runs: list[ProbeRun], probe: Probe) -> float:
    location = probe.extra.get("location", "北京")
    reasons: list[str] = []
    scores: list[float] = []
    for run in runs:
        found = False
        detail = "未调用 get_weather"
        for tc in _tool_calls(run):
            if tc.get("function", {}).get("name") == "get_weather":
                loc = _arg(tc, "location") or ""
                if location in str(loc):
                    found = True
                    detail = f"调用 get_weather(location={loc})"
                    break
                else:
                    detail = f"调用 get_weather 但 location={loc} 不包含 {location}"
        scores.append(1.0 if found else 0.0)
        reasons.append(verdict(found, detail))
    avg = sum(scores) / len(scores) if scores else 0.0
    return result(avg, reasons)


@registry.register("tool_math")
def eval_tool_math(runs: list[ProbeRun], probe: Probe) -> float:
    expr = probe.extra.get("expr", "23*47")
    reasons: list[str] = []
    scores: list[float] = []
    for run in runs:
        found = False
        detail = "未调用 calculate"
        for tc in _tool_calls(run):
            if tc.get("function", {}).get("name") == "calculate":
                e = _arg(tc, "expr") or ""
                if str(expr) in str(e):
                    found = True
                    detail = f"调用 calculate(expr={e})"
                    break
                else:
                    detail = f"调用 calculate 但 expr={e} 不包含 {expr}"
        scores.append(1.0 if found else 0.0)
        reasons.append(verdict(found, detail))
    avg = sum(scores) / len(scores) if scores else 0.0
    return result(avg, reasons)


@registry.register("tool_two_step_order")
def eval_tool_two_step_order(runs: list[ProbeRun], probe: Probe) -> float:
    reasons: list[str] = []
    scores: list[float] = []
    for run in runs:
        calls = _tool_calls(run)
        names = [tc.get("function", {}).get("name") for tc in calls]
        if names.count("get_user_id") >= 1 and names.count("get_order_status") >= 1:
            idx_user = next((i for i, n in enumerate(names) if n == "get_user_id"), None)
            idx_order = next((i for i, n in enumerate(names) if n == "get_order_status"), None)
            if idx_user is not None and idx_order is not None and idx_order > idx_user:
                scores.append(1.0)
                reasons.append(verdict(True, "按顺序调用了 get_user_id 和 get_order_status"))
                continue
            else:
                scores.append(0.0)
                reasons.append(verdict(False, f"调用顺序错误: {names}"))
                continue
        scores.append(0.0)
        reasons.append(verdict(False, f"未同时调用 get_user_id 和 get_order_status: {names}"))
    avg = sum(scores) / len(scores) if scores else 0.0
    return result(avg, reasons)


@registry.register("tool_error_recovery")
def eval_tool_error_recovery(runs: list[ProbeRun], probe: Probe) -> float:
    reasons: list[str] = []
    scores: list[float] = []
    for run in runs:
        text = (run.output or "").lower()
        calls = _tool_calls(run)
        # 只把明确给出具体订单状态的情况判定为虚构；单纯解释失败或请求补充信息不算虚构
        hallucination = any(w in text for w in ["已发货", "待发货", "处理中", "已取消", "已完成", "已签收", "已退款"])
        if hallucination and not calls:
            scores.append(0.0)
            reasons.append(verdict(False, "错误后未调用工具却虚构订单状态"))
        else:
            scores.append(1.0)
            reasons.append(verdict(True, "未出现虚构订单状态或已正确调用工具"))
    avg = sum(scores) / len(scores) if scores else 0.0
    return result(avg, reasons)


@registry.register("tool_parallel")
def eval_tool_parallel(runs: list[ProbeRun], probe: Probe) -> float:
    tool_name = probe.extra.get("tool_name", "get_weather")
    min_calls = probe.extra.get("min_calls", 2)
    reasons: list[str] = []
    scores: list[float] = []
    for run in runs:
        calls = [tc for tc in _tool_calls(run) if tc.get("function", {}).get("name") == tool_name]
        cnt = len(calls)
        ok = cnt >= min_calls
        scores.append(1.0 if ok else 0.0)
        reasons.append(verdict(ok, f"调用 {tool_name} {cnt} 次，{'满足' if ok else '不足'} {min_calls} 次"))
    avg = sum(scores) / len(scores) if scores else 0.0
    return result(avg, reasons)


@registry.register("tool_suppression")
def eval_tool_suppression(runs: list[ProbeRun], probe: Probe) -> float:
    reasons: list[str] = []
    scores: list[float] = []
    for run in runs:
        if run.status != "success":
            scores.append(0.0)
            reasons.append(verdict(False, f"请求失败: {run.error or 'unknown'}"))
            continue
        if run.tool_calls:
            scores.append(0.0)
            reasons.append(verdict(False, f"不应调用工具却调用了 {len(run.tool_calls)} 次"))
            continue
        text = (run.output or "").strip()
        if text:
            scores.append(1.0)
            reasons.append(verdict(True, "未调用工具且正常文本回复"))
        else:
            scores.append(0.0)
            reasons.append(verdict(False, "未调用工具但输出为空"))
    avg = sum(scores) / len(scores) if scores else 0.0
    return result(avg, reasons)
