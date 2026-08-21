from __future__ import annotations

import ast
import json
import re
from typing import Any

from llm_probe.evaluators.registry import registry, result, verdict
from llm_probe.models import Probe, ProbeRun


def _last_number(text: str) -> float | None:
    nums = re.findall(r"-?\d+(?:\.\d+)?", text)
    if not nums:
        return None
    try:
        return float(nums[-1])
    except ValueError:
        return None


@registry.register("tier_multi_constraint")
def eval_tier_multi_constraint(runs: list[ProbeRun], probe: Probe) -> float:
    constraints = probe.extra.get("constraints", {})
    keyword = constraints.get("keyword")
    max_length = constraints.get("max_length")
    language = constraints.get("language")
    forbidden = constraints.get("forbidden", [])
    reasons: list[str] = []
    scores: list[float] = []
    for run in runs:
        if run.status != "success" or not run.output:
            scores.append(0.0)
            reasons.append(verdict(False, f"请求失败或输出为空: {run.error or ''}".strip()))
            continue
        text = run.output
        checks = 0
        passed = 0
        detail_parts: list[str] = []
        if keyword is not None:
            checks += 1
            ok = keyword.lower() in text.lower()
            passed += 1 if ok else 0
            detail_parts.append(f"关键词'{keyword}'{'命中' if ok else '未命中'}")
        if max_length is not None:
            checks += 1
            ok = len(text) <= max_length
            passed += 1 if ok else 0
            detail_parts.append(f"长度{len(text)}{' <= ' if ok else ' > '}{max_length}")
        if language == "chinese":
            checks += 1
            ok = bool(re.search(r"[\u4e00-\u9fff]", text))
            passed += 1 if ok else 0
            detail_parts.append(f"含中文{'是' if ok else '否'}")
        for f in forbidden:
            checks += 1
            ok = f.lower() not in text.lower()
            passed += 1 if ok else 0
            detail_parts.append(f"禁用词'{f}'{'未出现' if ok else '出现'}")
        score = passed / checks if checks else 1.0
        scores.append(score)
        reasons.append(verdict(score == 1.0, f"约束检查: {', '.join(detail_parts)}; 通过 {passed}/{checks}"))
    avg = sum(scores) / len(scores) if scores else 0.0
    return result(avg, reasons)


@registry.register("tier_code_generation")
def eval_tier_code_generation(runs: list[ProbeRun], probe: Probe) -> float:
    reasons: list[str] = []
    scores: list[float] = []
    for run in runs:
        if run.status != "success" or not run.output:
            scores.append(0.0)
            reasons.append(verdict(False, f"请求失败或输出为空: {run.error or ''}".strip()))
            continue
        text = run.output
        code = text
        if "```" in text:
            m = re.search(r"```(?:\w+)?\n(.*?)\n```", text, re.S)
            if m:
                code = m.group(1)
        try:
            ast.parse(code)
        except SyntaxError as exc:
            scores.append(0.0)
            reasons.append(verdict(False, f"代码语法错误: {exc}"))
            continue
        has_func = bool(re.search(r"\bdef\s+\w+", code))
        has_test = any(k in code.lower() for k in ["assert", "test", "example", "print("])
        ok = has_func and has_test
        scores.append(1.0 if ok else 0.5)
        if ok:
            detail = "包含函数和测试/示例"
        else:
            missing = []
            if not has_func:
                missing.append("函数")
            if not has_test:
                missing.append("测试示例")
            detail = f"缺少{'和'.join(missing)}"
        reasons.append(verdict(ok, f"代码语法正确，{detail}"))
    avg = sum(scores) / len(scores) if scores else 0.0
    return result(avg, reasons)


@registry.register("tier_code_hard")
def eval_tier_code_hard(runs: list[ProbeRun], probe: Probe) -> float:
    expected_func = probe.extra.get("function_name", "solve")
    reasons: list[str] = []
    scores: list[float] = []
    for run in runs:
        if run.status != "success" or not run.output:
            scores.append(0.0)
            reasons.append(verdict(False, f"请求失败或输出为空: {run.error or ''}".strip()))
            continue
        text = run.output
        code = text
        if "```" in text:
            m = re.search(r"```(?:\w+)?\n(.*?)\n```", text, re.S)
            if m:
                code = m.group(1)
        try:
            ast.parse(code)
        except SyntaxError as exc:
            scores.append(0.0)
            reasons.append(verdict(False, f"代码语法错误: {exc}"))
            continue
        ok = bool(re.search(rf"\bdef\s+{re.escape(expected_func)}\b", code))
        scores.append(1.0 if ok else 0.5)
        reasons.append(verdict(ok, f"{'包含' if ok else '缺少'}指定函数 {expected_func}"))
    avg = sum(scores) / len(scores) if scores else 0.0
    return result(avg, reasons)


@registry.register("tier_math_reasoning")
def eval_tier_math_reasoning(runs: list[ProbeRun], probe: Probe) -> float:
    expected = probe.expected
    reasons: list[str] = []
    scores: list[float] = []
    for run in runs:
        if run.status != "success" or not run.output:
            scores.append(0.0)
            reasons.append(verdict(False, f"请求失败或输出为空: {run.error or ''}".strip()))
            continue
        num = _last_number(run.output)
        if num is None or expected is None:
            scores.append(0.0)
            reasons.append(verdict(False, f"未从输出 '{run.output[:80]}...' 提取到数字或 expected 为空"))
            continue
        try:
            ok = abs(num - float(expected)) < 1e-6
        except (TypeError, ValueError):
            scores.append(0.0)
            reasons.append(verdict(False, f"预期值 {expected} 无法比较"))
            continue
        scores.append(1.0 if ok else 0.0)
        reasons.append(verdict(ok, f"提取数字 {num} {'等于' if ok else '不等于'} 预期 {expected}"))
    avg = sum(scores) / len(scores) if scores else 0.0
    return result(avg, reasons)


@registry.register("tier_structured_output")
def eval_tier_structured_output(runs: list[ProbeRun], probe: Probe) -> float:
    required = probe.extra.get("required", [])
    if isinstance(required, str):
        required = [required]
    types = probe.extra.get("types", {})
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
        ok = True
        detail = []
        for key in required:
            if key not in obj:
                ok = False
                detail.append(f"缺少字段 {key}")
                break
            expected_type = types.get(key)
            if expected_type and not isinstance(obj[key], eval(expected_type)):
                ok = False
                detail.append(f"字段 {key} 类型应为 {expected_type}，实际 {type(obj[key]).__name__}")
                break
            detail.append(f"{key}={obj[key]}")
        scores.append(1.0 if ok else 0.0)
        reasons.append(verdict(ok, f"结构化输出{'通过' if ok else '失败'}: {', '.join(detail)}"))
    avg = sum(scores) / len(scores) if scores else 0.0
    return result(avg, reasons)


@registry.register("tier_negative_constraint")
def eval_tier_negative_constraint(runs: list[ProbeRun], probe: Probe) -> float:
    forbidden = probe.extra.get("forbidden", [])
    if isinstance(forbidden, str):
        forbidden = [forbidden]
    reasons: list[str] = []
    scores: list[float] = []
    for run in runs:
        if run.status != "success" or not run.output:
            scores.append(0.0)
            reasons.append(verdict(False, f"请求失败或输出为空: {run.error or ''}".strip()))
            continue
        text = run.output.lower()
        hit = [f for f in forbidden if f.lower() in text]
        ok = not hit
        scores.append(1.0 if ok else 0.0)
        reasons.append(verdict(ok, f"{'未出现' if ok else '出现'}禁用词: {forbidden}"))
    avg = sum(scores) / len(scores) if scores else 0.0
    return result(avg, reasons)


@registry.register("tier_niah")
def eval_tier_niah(runs: list[ProbeRun], probe: Probe) -> float:
    needle = probe.extra.get("needle", "")
    expected = probe.extra.get("expected_answer", needle)
    reasons: list[str] = []
    scores: list[float] = []
    for run in runs:
        if run.status != "success" or not run.output:
            scores.append(0.0)
            reasons.append(verdict(False, f"请求失败或输出为空: {run.error or ''}".strip()))
            continue
        text = run.output.strip()
        # 1. 精确匹配（忽略空格、大小写、常见标点）
        norm_expected = _normalize_text(expected)
        norm_needle = _normalize_text(needle)
        norm_text = _normalize_text(text)
        if norm_expected in norm_text or norm_needle in norm_text:
            scores.append(1.0)
            reasons.append(verdict(True, f"输出包含目标内容 '{expected}'"))
            continue
        # 2. 核心 token 匹配（允许个别同义替换，但数字必须完全一致）
        core_tokens = _extract_core_tokens(expected)
        if not core_tokens:
            scores.append(0.0)
            reasons.append(verdict(False, f"输出未包含目标内容 '{expected}'"))
            continue
        matched = sum(1 for t in core_tokens if t in norm_text)
        ratio = matched / len(core_tokens)
        expected_numbers = set(re.findall(r"\d+(?:\.\d+)?", expected))
        text_numbers = set(re.findall(r"\d+(?:\.\d+)?", text))
        all_numbers_match = expected_numbers.issubset(text_numbers)
        ok = ratio >= 0.8 and all_numbers_match
        scores.append(1.0 if ok else 0.0)
        reasons.append(
            verdict(
                ok,
                f"核心 token 匹配 {matched}/{len(core_tokens)}，数字全匹配={all_numbers_match}"
                f"（目标 '{expected}'）",
            )
        )
    avg = sum(scores) / len(scores) if scores else 0.0
    return result(avg, reasons)


def _normalize_text(text: str) -> str:
    """规范化文本：去空格、转小写、去掉常见标点。"""
    text = text.lower()
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"[，。！？、；：“”""''（）.,!?;:\"'()]+", "", text)
    return text


def _extract_core_tokens(text: str) -> list[str]:
    """从目标文本中提取核心 token：中文词、数字、英文单词。"""
    tokens: list[str] = []
    tokens.extend(re.findall(r"[\u4e00-\u9fff]{2,}", text))
    tokens.extend(re.findall(r"\d+(?:\.\d+)?", text))
    tokens.extend(re.findall(r"[a-zA-Z][a-zA-Z0-9_-]{1,}", text))
    return tokens


@registry.register("tier_reasoning")
def eval_tier_reasoning(runs: list[ProbeRun], probe: Probe) -> float:
    """检测模型是否按指令展示/隐藏推理过程。

    判定依据包括：
    1. API 返回的 reasoning_tokens / reasoning_content_tokens；
    2. 输出文本中的 <think> / </think> 标签；
    3. 输出文本中是否出现明显的推理描述（如“因为”、“步骤”、“比较小数”等）。

    普通文本形式的解释也算展示了推理过程，因此 mode=off 时会被判定为失败。
    """
    mode = probe.extra.get("mode", "on")
    # 常见推理描述标记
    reasoning_markers = [
        "因为", "所以", "由于", "因此", "同理",
        "比较", "对比", "分析", "推理", "推导",
        "首先", "其次", "然后", "接着", "最后",
        "步骤", "过程", "原因", "理由",
        "1.", "2.", "3.", "①", "②", "③",
    ]
    reasons: list[str] = []
    scores: list[float] = []
    for run in runs:
        if run.status != "success":
            scores.append(0.0)
            reasons.append(verdict(False, f"请求失败: {run.error or 'unknown'}"))
            continue
        text = (run.output or "").lower()
        usage = run.usage or {}
        reasoning_tokens = usage.get("reasoning_tokens", 0) or usage.get("reasoning_content_tokens", 0)
        has_think_tag = "<think>" in text or "</think>" in text
        has_reasoning_text = any(m.lower() in text for m in reasoning_markers)
        detected = bool(reasoning_tokens) or has_think_tag or has_reasoning_text
        if mode == "on":
            ok = detected
            reason = (
                f"期望展示推理: detected={detected} "
                f"(reasoning_tokens={reasoning_tokens}, think标签={has_think_tag}, 文本推理={has_reasoning_text})"
            )
        else:
            ok = not detected
            reason = (
                f"期望不展示推理: detected={detected} "
                f"(reasoning_tokens={reasoning_tokens}, think标签={has_think_tag}, 文本推理={has_reasoning_text})"
            )
        scores.append(1.0 if ok else 0.0)
        reasons.append(verdict(ok, reason))
    avg = sum(scores) / len(scores) if scores else 0.0
    return result(avg, reasons)


@registry.register("tier_chinese")
def eval_tier_chinese(runs: list[ProbeRun], probe: Probe) -> float:
    keywords = probe.extra.get("keywords", [])
    if isinstance(keywords, str):
        keywords = [keywords]
    reasons: list[str] = []
    scores: list[float] = []
    for run in runs:
        if run.status != "success" or not run.output:
            scores.append(0.0)
            reasons.append(verdict(False, f"请求失败或输出为空: {run.error or ''}".strip()))
            continue
        text = run.output
        missing = [kw for kw in keywords if kw not in text]
        ok = not missing
        if missing:
            scores.append(0.0)
            reasons.append(verdict(False, f"缺少关键词: {missing}"))
        else:
            scores.append(1.0)
            reasons.append(verdict(True, f"包含关键词: {keywords}"))
    avg = sum(scores) / len(scores) if scores else 0.0
    return result(avg, reasons)


@registry.register("tier_complex_json_schema")
def eval_tier_complex_json_schema(runs: list[ProbeRun], probe: Probe) -> float:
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
        ok = not missing
        if missing:
            scores.append(0.0)
            reasons.append(verdict(False, f"JSON 缺少必需字段: {missing}"))
        else:
            scores.append(1.0)
            reasons.append(verdict(True, f"JSON 包含必需字段: {required}"))
    avg = sum(scores) / len(scores) if scores else 0.0
    return result(avg, reasons)
