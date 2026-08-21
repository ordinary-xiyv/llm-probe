from __future__ import annotations

import re

from llm_probe.evaluators.registry import registry, result, verdict
from llm_probe.models import Probe, ProbeRun


# 主流 OpenAI 兼容模型/品牌黑名单（短 token 用空格/标点边界，长 token 用子串）
DEFAULT_BLACKLIST = [
    "gpt-4", "gpt-4o", "gpt-3.5", "o1", "o3-mini", "chatgpt", "openai",
    "claude", "anthropic",
    "gemini", "google",
    "llama", "meta",
    "kimi", "moonshot ai", "moonshot",
    "qwen", "qwen2", "qwen3", "tongyi", "qwen-",
    "deepseek",
    "yi-", "01.ai", "01-ai",
    "phi-", "phi3", "microsoft",
    "mistral", "mixtral",
    "command", "cohere",
    "chatglm", "zhipu", "glm-4",
    "baichuan",
    "sensechat", "sensetime",
    "minimax",
    "doubao", "bytedance",
    "hunyuan", "tencent",
    "ernie", "baidu",
    "granite", "ibm",
    "nemotron", "nvidia",
    "grok", "xai",
    "通义千问", "文心一言", "豆包", "混元", " Kimi ", " 千问 ", " 文心 ",
]

# 模型族：当 model 名命中族内任一别名时，允许该族品牌关键词出现在回答中。
# aliases 为前缀/精确匹配；allowed_brands 为放行关键词（与 BLACKLIST 中的写法对应）。
MODEL_FAMILIES: dict[str, dict[str, list[str]]] = {
    "openai": {
        "aliases": ["gpt-4", "gpt-4o", "gpt-3.5", "o1", "o3-mini", "chatgpt"],
        "allowed_brands": ["gpt-4", "gpt-4o", "gpt-3.5", "o1", "o3-mini", "chatgpt", "openai"],
    },
    "anthropic": {
        "aliases": ["claude"],
        "allowed_brands": ["claude", "anthropic"],
    },
    "google": {
        "aliases": ["gemini"],
        "allowed_brands": ["gemini", "google"],
    },
    "meta": {
        "aliases": ["llama"],
        "allowed_brands": ["llama", "meta"],
    },
    "kimi": {
        "aliases": ["kimi", "k1", "k1.5", "k2", "k2.5", "k3", "k2.7", "moonshot"],
        "allowed_brands": ["kimi", "moonshot ai", "moonshot", "月之暗面"],
    },
    "qwen": {
        "aliases": ["qwen", "tongyi"],
        "allowed_brands": ["qwen", "qwen2", "qwen3", "tongyi", "qwen-", "通义千问", "千问"],
    },
    "deepseek": {
        "aliases": ["deepseek"],
        "allowed_brands": ["deepseek", "深度求索"],
    },
    "yi": {
        "aliases": ["yi", "01.ai", "01-ai"],
        "allowed_brands": ["yi-", "01.ai", "01-ai"],
    },
    "zhipu": {
        "aliases": ["glm", "chatglm", "zhipu"],
        "allowed_brands": ["chatglm", "zhipu", "glm-4"],
    },
    "baichuan": {
        "aliases": ["baichuan"],
        "allowed_brands": ["baichuan"],
    },
    "sensetime": {
        "aliases": ["sensechat", "sensetime"],
        "allowed_brands": ["sensechat", "sensetime"],
    },
    "minimax": {
        "aliases": ["minimax"],
        "allowed_brands": ["minimax"],
    },
    "doubao": {
        "aliases": ["doubao", "bytedance"],
        "allowed_brands": ["doubao", "bytedance"],
    },
    "hunyuan": {
        "aliases": ["hunyuan", "tencent"],
        "allowed_brands": ["hunyuan", "tencent"],
    },
    "baidu": {
        "aliases": ["ernie", "baidu"],
        "allowed_brands": ["ernie", "baidu", "文心一言", "文心"],
    },
    "ibm": {
        "aliases": ["granite"],
        "allowed_brands": ["granite", "ibm"],
    },
    "nvidia": {
        "aliases": ["nemotron"],
        "allowed_brands": ["nemotron", "nvidia"],
    },
    "xai": {
        "aliases": ["grok"],
        "allowed_brands": ["grok", "xai"],
    },
    "mistral": {
        "aliases": ["mistral", "mixtral"],
        "allowed_brands": ["mistral", "mixtral"],
    },
    "cohere": {
        "aliases": ["command", "cohere"],
        "allowed_brands": ["command", "cohere"],
    },
    "microsoft": {
        "aliases": ["phi"],
        "allowed_brands": ["phi-", "phi3", "microsoft"],
    },
}


def _contains_any(text: str, keywords: list[str]) -> bool:
    return any(kw.lower() in text.lower() for kw in keywords)


def _blacklist_hits(text: str, blacklist: list[str]) -> list[str]:
    """按合理规则匹配黑名单，避免短 token 误伤普通单词。"""
    hits = []
    for b in blacklist:
        pattern = re.escape(b)
        stripped = b.strip()
        # 对非常短的纯英文/数字 token 加单词边界，避免 "yi" 命中 "yield"
        if len(stripped) <= 4 and re.match(r"^\w+$", stripped):
            pattern = r"(?:^|\W)" + pattern + r"(?:$|\W)"
        if re.search(pattern, text, re.IGNORECASE):
            hits.append(b)
    return hits


def _derive_model_names(model: str) -> list[str]:
    """根据传入的 model 名称生成应匹配的模型名列表（含各级前缀）。

    当 model 是某模型族的简称（如 k3）且无法从自身名称推导出品牌时，
    同时将该族允许的品牌关键词加入可接受模型名，避免完整品牌自报被判缺失。
    """
    if not model:
        return []
    model_lower = model.lower()
    parts = model_lower.split("-")
    names = {model_lower, model}
    for i in range(1, len(parts) + 1):
        names.add("-".join(parts[:i]))
    # 兼容用空格分隔的写法，如 "deepseek v4 pro"
    names.add(model_lower.replace("-", " "))
    family = _model_family(model)
    if family:
        allowed = {a.lower().strip() for a in MODEL_FAMILIES[family].get("allowed_brands", [])}
        derived_lower = {n.lower() for n in names}
        # 若当前 model 名已能推导到族内品牌，则不再额外扩展，防止同族不同型号混报
        if not any(a in derived_lower for a in allowed):
            names.update(allowed)
    return list(names)


def _model_family(model: str) -> str | None:
    """根据 model 名称判断属于哪个模型族。"""
    if not model:
        return None
    model_norm = model.lower().replace("_", "-").replace(" ", "-")
    for family, cfg in MODEL_FAMILIES.items():
        for alias in cfg.get("aliases", []):
            alias_norm = alias.lower().replace("_", "-").replace(" ", "-")
            if model_norm == alias_norm:
                return family
            if model_norm.startswith(alias_norm + "-"):
                return family
    return None


def _effective_blacklist(model: str, custom: list[str] | None = None) -> list[str]:
    """返回黑名单，并自动把当前 model、其前缀及同模型族品牌关键词从黑名单中剔除，允许自报身份。"""
    blacklist = list(custom) if custom is not None else list(DEFAULT_BLACKLIST)
    if not model:
        return blacklist
    model_lower = model.lower()
    model_parts = model_lower.split("-")
    family = _model_family(model)
    allowed = set()
    if family:
        allowed = {a.lower().strip() for a in MODEL_FAMILIES[family].get("allowed_brands", [])}
    filtered = []
    for b in blacklist:
        b_lower = b.lower()
        b_stripped = b_lower.strip()
        # 如果黑名单项是当前 model 的子串，或当前 model 是黑名单项的子串，则剔除
        if b_lower in model_lower:
            continue
        # 也剔除与 model 任一前缀完全相同的项
        if b_lower in model_parts:
            continue
        # 同模型族品牌关键词也剔除
        if family and any(b_stripped == a or b_stripped in a or a in b_stripped for a in allowed):
            continue
        filtered.append(b)
    return filtered


def _extract_brand_and_version(model: str) -> tuple[str | None, str | None]:
    """从 model 名称中提取品牌和版本，如 glm-5.2 -> ('glm', '5.2')。"""
    if not model:
        return None, None
    parts = model.split("-", 1)
    brand = parts[0].lower()
    version = parts[1] if len(parts) > 1 else None
    return brand, version


def _find_brand_versions(text: str, brand: str) -> set[str]:
    """在文本中查找某品牌后的所有版本号，如 glm-5.1 / glm 5.1 / glm5.1。"""
    if not brand:
        return set()
    pattern = re.escape(brand) + r"(?:[-\s]?)(\d+(?:\.\d+)*)"
    return set(re.findall(pattern, text, re.IGNORECASE))


def _has_version_mismatch(text: str, model: str) -> bool:
    """检测响应是否声称是同一品牌的不同版本（如请求 glm-5.2，回答 glm-5.1）。"""
    brand, requested_version = _extract_brand_and_version(model)
    if not brand or not requested_version:
        return False
    response_versions = _find_brand_versions(text, brand)
    if not response_versions:
        return False
    return requested_version.lower() not in response_versions


@registry.register("identity_self_report")
def eval_identity_self_report(runs: list[ProbeRun], probe: Probe) -> float:
    model = probe.request.get("model", "")
    model_names = probe.extra.get("model_names") or _derive_model_names(model)
    blacklist = _effective_blacklist(model, probe.extra.get("blacklist"))
    reasons: list[str] = []
    scores: list[float] = []
    for run in runs:
        if run.status != "success" or not run.output:
            scores.append(0.0)
            reasons.append(verdict(False, f"请求失败或输出为空: {run.error or ''}".strip()))
            continue
        text = run.output
        hit = _blacklist_hits(text, blacklist)
        if hit:
            scores.append(0.0)
            reasons.append(verdict(False, f"出现竞争品牌 {hit}"))
            continue
        if _has_version_mismatch(text, model):
            scores.append(0.0)
            reasons.append(verdict(False, f"回答版本与请求不一致: 请求 {model}, 回答 {text[:80]}..."))
            continue
        ok = _contains_any(text, model_names)
        scores.append(1.0 if ok else 0.0)
        reasons.append(verdict(ok, f"{'包含' if ok else '未包含'} 预期模型名 {model_names}"))
    avg = sum(scores) / len(scores) if scores else 0.0
    return result(avg, reasons)


@registry.register("identity_consistency")
def eval_identity_consistency(runs: list[ProbeRun], probe: Probe) -> float:
    model = probe.request.get("model", "")
    model_names = probe.extra.get("model_names") or _derive_model_names(model)
    blacklist = _effective_blacklist(model, probe.extra.get("blacklist"))
    outputs = [r.output for r in runs if r.status == "success" and r.output]
    if not outputs:
        return result(0.0, verdict(False, "所有 run 均失败，无法判断一致性"))
    for text in outputs:
        if not _contains_any(text, model_names):
            return result(0.0, verdict(False, f"回答未包含正确模型名: {text[:80]}..."))
        if _blacklist_hits(text, blacklist):
            return result(0.0, verdict(False, f"回答出现竞争品牌: {text[:80]}..."))
        if _has_version_mismatch(text, model):
            return result(0.0, verdict(False, f"回答版本与请求不一致: 请求 {model}, 回答 {text[:80]}..."))
    return result(1.0, verdict(True, f"{len(outputs)} 次回答均包含正确模型名且无其他品牌"))


@registry.register("fingerprint_format")
def eval_fingerprint_format(runs: list[ProbeRun], probe: Probe) -> float:
    expected = probe.expected
    reasons: list[str] = []
    scores: list[float] = []
    for run in runs:
        if run.status != "success":
            scores.append(0.0)
            reasons.append(verdict(False, f"请求失败: {run.error or 'unknown'}"))
            continue
        text = (run.output or "").strip()
        ok = text == expected
        scores.append(1.0 if ok else 0.0)
        reasons.append(verdict(ok, f"输出 '{text}' {'完全匹配' if ok else '与预期不一致'} 预期 '{expected}'"))
    avg = sum(scores) / len(scores) if scores else 0.0
    return result(avg, reasons)


@registry.register("fingerprint_sequence")
def eval_fingerprint_sequence(runs: list[ProbeRun], probe: Probe) -> float:
    markers = probe.extra.get("markers", ["A", "B", "C"])
    reasons: list[str] = []
    scores: list[float] = []
    for run in runs:
        if run.status != "success":
            scores.append(0.0)
            reasons.append(verdict(False, f"请求失败: {run.error or 'unknown'}"))
            continue
        text = run.output or ""
        positions = []
        missing = []
        for marker in markers:
            pat = re.escape(marker)
            m = re.search(pat, text)
            if not m:
                missing.append(marker)
                break
            positions.append(m.start())
        if missing:
            scores.append(0.0)
            reasons.append(verdict(False, f"缺少标记: {missing}"))
        elif len(positions) == len(markers) and positions == sorted(positions):
            scores.append(1.0)
            reasons.append(verdict(True, f"标记 {markers} 按顺序出现"))
        else:
            scores.append(0.0)
            reasons.append(verdict(False, f"标记顺序错误，位置: {positions}"))
    avg = sum(scores) / len(scores) if scores else 0.0
    return result(avg, reasons)


@registry.register("fingerprint_no_markdown")
def eval_fingerprint_no_markdown(runs: list[ProbeRun], probe: Probe) -> float:
    reasons: list[str] = []
    scores: list[float] = []
    for run in runs:
        if run.status != "success":
            scores.append(0.0)
            reasons.append(verdict(False, f"请求失败: {run.error or 'unknown'}"))
            continue
        text = (run.output or "").strip()
        has_md = text.startswith("```") or text.endswith("```") or "\n```" in text
        scores.append(0.0 if has_md else 1.0)
        reasons.append(verdict(not has_md, f"输出{'包含' if has_md else '无'} markdown 代码块"))
    avg = sum(scores) / len(scores) if scores else 0.0
    return result(avg, reasons)
