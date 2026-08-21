from __future__ import annotations

import math
from typing import Any

from llm_probe.models import DimensionScore, ProbeResult, ProbeRun

ALL_DIMENSIONS = ["Protocol", "Stream", "Usage", "Route", "Network", "Fingerprint", "Capability", "Tier", "Diversity", "Param"]
DIMENSION_GROUPS = {
    "functional": {"Protocol", "Stream", "Usage", "Route", "Network"},
    "intelligence": {"Fingerprint", "Capability", "Tier", "Diversity", "Param"},
}


def status_of(score: float) -> str:
    if score >= 80:
        return "pass"
    if score >= 60:
        return "warn"
    return "fail"


def aggregate(results: list[ProbeResult]) -> dict[str, Any]:
    dim_scores: dict[str, list[float]] = {}
    dim_weights: dict[str, list[float]] = {}
    for r in results:
        dim_scores.setdefault(r.dimension, []).append(r.score * r.weight)
        dim_weights.setdefault(r.dimension, []).append(r.weight)

    dimensions: list[DimensionScore] = []
    for dim in ALL_DIMENSIONS:
        scores = dim_scores.get(dim, [])
        weights = dim_weights.get(dim, [])
        if scores:
            s = sum(scores) / sum(weights) * 100
        else:
            s = 100.0  # 无探测时默认满分
        dimensions.append(DimensionScore(name=dim, score=round(s, 2), status=status_of(s)))

    functional = [d.score for d in dimensions if d.name in DIMENSION_GROUPS["functional"]]
    intelligence = [d.score for d in dimensions if d.name in DIMENSION_GROUPS["intelligence"]]
    overall_risk = round(sum(100 - d.score for d in dimensions) / len(dimensions), 2) if dimensions else 0.0

    return {
        "dimensions": dimensions,
        "functional_score": round(sum(functional) / len(functional), 2) if functional else 0.0,
        "intelligence_score": round(sum(intelligence) / len(intelligence), 2) if intelligence else 0.0,
        "overall_risk": overall_risk,
        "status": status_of(100 - overall_risk),
    }


def route_penalty(results: list[ProbeResult], requested_model: str) -> tuple[float, list[str]]:
    penalty = 0.0
    reasons: list[str] = []
    mismatch_count = 0
    for r in results:
        if r.dimension != "Protocol":
            continue
        for run in r.runs:
            if run.status != "success" or not run.raw_response:
                continue
            resp_model = run.raw_response.get("model")
            if resp_model and resp_model != requested_model:
                mismatch_count += 1
    if mismatch_count:
        penalty += min(100.0, mismatch_count * 10.0)
        reasons.append(f"发现 {mismatch_count} 次响应 model 字段与请求不一致")

    identity_fp_failures = [
        r for r in results
        if r.dimension in ("Fingerprint", "Identity") and r.score < 0.3
    ]
    if identity_fp_failures:
        penalty += 10.0
        reasons.append("行为指纹/身份探测大面积失败，疑似存在改写层")
    return penalty, reasons


def apply_route_adjustment(results: list[ProbeResult], agg: dict[str, Any], requested_model: str) -> dict[str, Any]:
    penalty, reasons = route_penalty(results, requested_model)
    route_dim = next((d for d in agg["dimensions"] if d.name == "Route"), None)
    if route_dim:
        route_dim.score = max(0.0, route_dim.score - penalty)
        route_dim.status = status_of(route_dim.score)
    if reasons:
        agg["route_penalty_reasons"] = reasons
    overall_risk = round(sum(100 - d.score for d in agg["dimensions"]) / len(agg["dimensions"]), 2)
    agg["overall_risk"] = overall_risk
    agg["status"] = status_of(100 - overall_risk)
    return agg


def compute_network_metrics(results: list[ProbeResult]) -> dict[str, Any]:
    # 网络指标仅统计 dimension=Network 的专用探测，且排除预热阶段请求
    all_runs: list[ProbeRun] = []
    for r in results:
        if r.dimension == "Network":
            all_runs.extend([run for run in r.runs if not run.warmup])
    successful = [r for r in all_runs if r.status == "success"]
    # 流式首包时间即首 token 时间（TTFT）
    ttfts = [r.ttft_ms for r in successful if r.ttft_ms is not None]
    throughputs: list[float] = []
    stream_events: list[int] = []
    for r in successful:
        if r.stream_events:
            stream_events.append(r.stream_events)
        output_tokens = r.usage.get("completion_tokens", 0) if r.usage else 0
        if r.ttft_ms is not None and r.latency_ms > r.ttft_ms and output_tokens > 0:
            duration = (r.latency_ms - r.ttft_ms) / 1000.0
            throughputs.append(output_tokens / duration)

    def _percentile(values: list[float], p: float) -> float:
        if not values:
            return 0.0
        s = sorted(values)
        k = (len(s) - 1) * p
        f = math.floor(k)
        c = math.ceil(k)
        if f == c:
            return s[int(k)]
        return s[f] * (c - k) + s[c] * (k - f)

    timeouts = sum(1 for r in all_runs if r.status == "error" and "timeout" in (r.error or "").lower())

    # 基于压力测试时间窗口计算 RPS / TPS
    pressure_results = [
        r for r in results
        if r.dimension == "Network" and r.pressure_start_ms is not None and r.pressure_end_ms is not None
    ]
    if pressure_results:
        min_start = min(r.pressure_start_ms for r in pressure_results)
        max_end = max(r.pressure_end_ms for r in pressure_results)
        pressure_duration_s = (max_end - min_start) / 1000.0
    else:
        pressure_duration_s = 0.0

    total_input_tokens = sum((r.usage or {}).get("prompt_tokens", 0) for r in successful)
    rps = len(successful) / pressure_duration_s if pressure_duration_s > 0 else 0.0
    input_tps = total_input_tokens / pressure_duration_s if pressure_duration_s > 0 else 0.0
    rps_detail = f"{len(successful)} / {pressure_duration_s:.2f}s = {rps:.2f}" if pressure_duration_s > 0 else "N/A"
    input_tps_detail = f"{total_input_tokens} / {pressure_duration_s:.2f}s = {input_tps:.2f}" if pressure_duration_s > 0 else "N/A"

    return {
        "avg_ttft_ms": round(sum(ttfts) / len(ttfts), 2) if ttfts else 0.0,
        "p50_ttft_ms": round(_percentile(ttfts, 0.50), 2) if ttfts else 0.0,
        "p90_ttft_ms": round(_percentile(ttfts, 0.90), 2) if ttfts else 0.0,
        "avg_throughput_tps": round(sum(throughputs) / len(throughputs), 2) if throughputs else 0.0,
        "avg_streaming_events": round(sum(stream_events) / len(stream_events), 2) if stream_events else 0.0,
        "rps": round(rps, 2),
        "input_tps": round(input_tps, 2),
        "rps_detail": rps_detail,
        "input_tps_detail": input_tps_detail,
        "pressure_duration_s": round(pressure_duration_s, 2),
        "timeouts": timeouts,
        "successful_probes": len(successful),
    }
