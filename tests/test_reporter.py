import pytest

from llm_probe.models import Report
from llm_probe.reporter import Reporter


@pytest.fixture
def tmp_report(tmp_path):
    return Report(
        meta={"model": "m", "base_url": "http://x", "report_id": "r", "run_at": "now"},
        summary={
            "overall_risk": 0,
            "functional_score": 100,
            "intelligence_score": 100,
            "status": "pass",
        },
        dimensions=[],
        network={
            "avg_total_latency_ms": 0,
            "p95_total_latency_ms": 0,
            "avg_ttft_ms": 0,
            "p50_ttft_ms": 0,
            "p90_ttft_ms": 0,
            "avg_throughput_tps": 0,
            "avg_streaming_events": 0,
            "rps": 0,
            "input_tps": 0,
            "rps_detail": "",
            "input_tps_detail": "",
            "pressure_duration_s": 0,
            "timeouts": 0,
            "successful_probes": 1,
        },
        billing={
            "baseline_cny": 0.0,
            "actual_cny": 0.0,
            "overall_ratio": 1.0,
            "cache_hit_rate": 0.0,
        },
        probe_summaries=[
            {
                "probe_id": "p-1",
                "dimension": "Param",
                "score": 1.0,
                "weight": 1.0,
                "purpose": "测试中文",
                "runs": [
                    {
                        "run_index": 0,
                        "status": "success",
                        "tokens": {"input": 1, "output": 2, "cached": 0},
                        "costs": {"baseline": 0.0, "actual": 0.0, "ratio": 1.0},
                        "latency_ms": 0.0,
                        "verdict": "[通过] 通过",
                        "raw_request": {"messages": [{"role": "user", "content": "你好"}]},
                        "raw_response": {"choices": [{"message": {"content": "世界"}}]},
                    }
                ],
            }
        ],
        calculation={
            "overall_risk": "",
            "functional_score": "",
            "intelligence_score": "",
            "dimension_score": "",
            "route_penalty": [],
            "network": {
                "rps_detail": "",
                "input_tps_detail": "",
            },
            "billing": {
                "baseline": "",
                "actual": "",
                "overall_ratio": "",
                "cache_hit_rate": "",
                "per_run": "",
            },
        },
    )


def test_html_report_preserves_chinese_in_raw_json(tmp_path, tmp_report) -> None:
    """原始请求/响应中的中文应在 HTML 中直接显示，而不是被转义为 \\uXXXX。"""
    reporter = Reporter(tmp_path)
    html = reporter.write_html(tmp_report).read_text(encoding="utf-8")

    assert "你好" in html, "HTML 中应保留原始请求里的中文"
    assert "世界" in html, "HTML 中应保留原始响应里的中文"
    # 确保没有使用默认 tojson 的 \\uXXXX 转义形式
    assert "\\u4f60\\u597d" not in html
    assert "\\u4e16\\u754c" not in html


def test_tojson_cn_filter_is_html_safe() -> None:
    """tojson_cn 保留中文的同时，仍应转义 HTML 特殊字符，避免注入。"""
    from jinja2.utils import htmlsafe_json_dumps
    from llm_probe.reporter import _json_dumps_with_chinese

    payload = {"content": "<script>中文</script>", "amp": "a & b"}
    out = htmlsafe_json_dumps(payload, dumps=_json_dumps_with_chinese, indent=2)

    assert "<script>" not in out
    assert "中文" in out
    assert "\\u003cscript\\u003e" in out
    assert "\\u0026" in out
