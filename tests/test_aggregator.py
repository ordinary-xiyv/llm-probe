from llm_probe.aggregator import aggregate, compute_network_metrics, status_of
from llm_probe.models import ProbeResult, ProbeRun


def make_result(dimension, score, weight=1.0, pressure_start_ms=None, pressure_end_ms=None):
    result = ProbeResult(
        probe_id=f"{dimension.lower()}-1",
        dimension=dimension,
        score=score,
        weight=weight,
        runs=[ProbeRun(run_index=0, status="success", latency_ms=100)],
    )
    if pressure_start_ms is not None:
        result.pressure_start_ms = pressure_start_ms
    if pressure_end_ms is not None:
        result.pressure_end_ms = pressure_end_ms
    return result


def test_status_of():
    assert status_of(85) == "pass"
    assert status_of(70) == "warn"
    assert status_of(50) == "fail"


def test_aggregate():
    results = [
        make_result("Protocol", 1.0),
        make_result("Stream", 1.0),
        make_result("Usage", 0.93),
        make_result("Network", 0.95),
        make_result("Fingerprint", 0.56),
        make_result("Capability", 0.95),
        make_result("Tier", 0.67),
        make_result("Diversity", 0.88),
        make_result("Param", 1.0),
    ]
    agg = aggregate(results)
    dims = {d.name: d.score for d in agg["dimensions"]}
    assert dims["Protocol"] == 100.0
    assert dims["Usage"] == 93.0
    assert dims["Network"] == 95.0
    assert dims["Fingerprint"] == 56.0
    assert dims["Route"] == 100.0
    assert dims["Diversity"] == 88.0
    assert agg["functional_score"] == 97.6
    assert agg["intelligence_score"] == 81.2


def test_network_metrics():
    results = [
        make_result("Network", 1.0, pressure_start_ms=0.0, pressure_end_ms=1000.0),
        make_result("Network", 1.0, pressure_start_ms=0.0, pressure_end_ms=1000.0),
    ]
    results[0].runs[0].latency_ms = 100
    results[0].runs[0].ttft_ms = 50
    results[0].runs[0].usage = {"prompt_tokens": 30, "completion_tokens": 10}
    results[0].runs[0].stream_events = 5
    results[1].runs[0].latency_ms = 200
    results[1].runs[0].ttft_ms = 80
    results[1].runs[0].usage = {"prompt_tokens": 30, "completion_tokens": 20}
    results[1].runs[0].stream_events = 10
    metrics = compute_network_metrics(results)
    assert metrics["avg_ttft_ms"] == 65.0
    assert metrics["p50_ttft_ms"] == 65.0
    assert metrics["p90_ttft_ms"] == 77.0
    assert metrics["avg_streaming_events"] == 7.5
    assert metrics["successful_probes"] == 2
    # 压力窗口 1s，2 个成功请求，60 个输入 token
    assert metrics["rps"] == 2.0
    assert metrics["input_tps"] == 60.0
    assert metrics["rps_detail"] == "2 / 1.00s = 2.00"
    assert metrics["input_tps_detail"] == "60 / 1.00s = 60.00"


def test_network_metrics_only_counts_network_dimension():
    # 非 Network 维度的结果不应计入网络指标
    results = [
        make_result("Protocol", 1.0, pressure_start_ms=0.0, pressure_end_ms=1000.0),
        make_result("Network", 1.0, pressure_start_ms=0.0, pressure_end_ms=1000.0),
    ]
    results[0].runs[0].latency_ms = 100
    results[0].runs[0].ttft_ms = 50
    results[0].runs[0].usage = {"prompt_tokens": 30, "completion_tokens": 10}
    results[0].runs[0].stream_events = 5
    results[1].runs[0].latency_ms = 200
    results[1].runs[0].ttft_ms = 80
    results[1].runs[0].usage = {"prompt_tokens": 30, "completion_tokens": 20}
    results[1].runs[0].stream_events = 10
    metrics = compute_network_metrics(results)
    # 应只统计 Network 维度的 run
    assert metrics["avg_ttft_ms"] == 80.0
    assert metrics["p50_ttft_ms"] == 80.0
    assert metrics["p90_ttft_ms"] == 80.0
    assert metrics["avg_streaming_events"] == 10.0
    assert metrics["successful_probes"] == 1
    assert metrics["rps"] == 1.0
    assert metrics["input_tps"] == 30.0


def test_network_metrics_excludes_warmup():
    # 预热请求不应计入网络指标
    result = make_result("Network", 1.0, pressure_start_ms=0.0, pressure_end_ms=1000.0)
    result.runs = [
        ProbeRun(run_index=0, status="success", latency_ms=100, ttft_ms=50, usage={"prompt_tokens": 30, "completion_tokens": 10}, stream_events=5, warmup=True),
        ProbeRun(run_index=1, status="success", latency_ms=200, ttft_ms=80, usage={"prompt_tokens": 30, "completion_tokens": 20}, stream_events=10, warmup=False),
    ]
    metrics = compute_network_metrics([result])
    assert metrics["avg_ttft_ms"] == 80.0
    assert metrics["successful_probes"] == 1
    assert metrics["rps"] == 1.0
    assert metrics["input_tps"] == 30.0
