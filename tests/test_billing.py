from llm_probe.billing import BillingAuditor
from llm_probe.models import PricingConfig, ProbeResult, ProbeRun


def test_compute_with_cache():
    pricing = PricingConfig(input_per_1m=2.0, output_per_1m=8.0, cached_input_per_1m=0.5)
    auditor = BillingAuditor(pricing)
    cost = auditor.compute({"input": 1000, "output": 100, "cached": 800, "cache_creation": 0})
    baseline = 1000 * 2 / 1e6 + 100 * 8 / 1e6
    actual = 200 * 2 / 1e6 + 100 * 8 / 1e6 + 800 * 0.5 / 1e6
    assert cost["baseline"] == round(baseline, 6)
    assert cost["actual"] == round(actual, 6)
    assert cost["ratio"] < 1.0


def test_aggregate():
    pricing = PricingConfig(input_per_1m=2.0, output_per_1m=8.0)
    auditor = BillingAuditor(pricing)
    results = [
        ProbeResult(probe_id="p1", dimension="Protocol", score=1.0, weight=1.0,
                    runs=[ProbeRun(run_index=0, status="success")],
                    tokens={"input": 1000, "output": 100, "cached": 0, "cache_creation": 0},
                    costs=auditor.compute({"input": 1000, "output": 100, "cached": 0, "cache_creation": 0})),
    ]
    agg = auditor.aggregate(results)
    assert agg["baseline_cny"] > 0
    assert agg["overall_ratio"] == 1.0
