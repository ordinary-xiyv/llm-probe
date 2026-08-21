from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field


class EndpointConfig(BaseModel):
    base_url: str
    api_key: str
    model: str
    timeout: int = 60


class RunConfig(BaseModel):
    concurrency: int = 5
    retry: int = 1
    seed: int | None = 42
    requests_per_second: float | None = None


class PricingConfig(BaseModel):
    input_per_1m: float
    output_per_1m: float
    cached_input_per_1m: float | None = None
    cache_creation_per_1m: float | None = None


class Probe(BaseModel):
    id: str
    dimension: str
    repeat: int = 1
    weight: float = 1.0
    evaluator: str
    purpose: str | None = None
    request: dict[str, Any]
    tools: list[dict[str, Any]] | None = None
    tool_responses: dict[str, Any] | None = None
    response_format: dict[str, Any] | None = None
    expected_schema: dict[str, Any] | None = None
    expected: Any = None
    extra: dict[str, Any] = Field(default_factory=dict)


class ProbeRun(BaseModel):
    run_index: int
    status: Literal["success", "error"]
    latency_ms: float = 0.0
    ttft_ms: float | None = None
    output: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    usage: dict[str, Any] | None = None
    finish_reason: str | None = None
    error: str | None = None
    error_detail: str | None = None
    raw_request: dict[str, Any] | None = None
    raw_response: dict[str, Any] | None = None
    stream_events: int = 0
    # 压力测试预热标记：预热阶段请求不计入评分与网络指标
    warmup: bool = False


class ProbeResult(BaseModel):
    probe_id: str
    dimension: str
    score: float
    weight: float
    runs: list[ProbeRun]
    verdicts: list[str] = Field(default_factory=list)
    tokens: dict[str, int] = Field(
        default_factory=lambda: {"input": 0, "output": 0, "cached": 0, "cache_creation": 0}
    )
    costs: dict[str, float] = Field(
        default_factory=lambda: {"baseline": 0.0, "actual": 0.0, "ratio": 1.0}
    )
    latency_ms: float = 0.0
    # 压力测试专用：batch 内首次请求开始到最后一次请求结束的时间窗口（毫秒）
    pressure_start_ms: float | None = None
    pressure_end_ms: float | None = None


class DimensionScore(BaseModel):
    name: str
    score: float
    status: Literal["pass", "warn", "fail"]


class Report(BaseModel):
    meta: dict[str, Any]
    summary: dict[str, Any]
    dimensions: list[DimensionScore]
    network: dict[str, Any]
    billing: dict[str, Any]
    probe_summaries: list[dict[str, Any]]
    calculation: dict[str, Any]

    @classmethod
    def build_meta(cls, endpoint: EndpointConfig) -> dict[str, Any]:
        return {
            "model": endpoint.model,
            "base_url": endpoint.base_url,
            "report_id": str(uuid.uuid4()),
            "run_at": datetime.now(timezone.utc).isoformat(),
        }
