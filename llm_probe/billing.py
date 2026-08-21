from __future__ import annotations

from llm_probe.models import PricingConfig, ProbeResult


class BillingAuditor:
    def __init__(self, pricing: PricingConfig):
        self.pricing = pricing

    def compute(self, tokens: dict[str, int], actual_cost: float | None = None) -> dict[str, float]:
        inp = tokens.get("input", 0)
        out = tokens.get("output", 0)
        baseline = inp * self.pricing.input_per_1m / 1e6 + out * self.pricing.output_per_1m / 1e6

        if actual_cost is not None:
            actual = actual_cost
        else:
            cached = tokens.get("cached", 0)
            cache_creation = tokens.get("cache_creation", 0)
            cached_rate = self.pricing.cached_input_per_1m or self.pricing.input_per_1m
            creation_rate = self.pricing.cache_creation_per_1m or self.pricing.input_per_1m
            actual = (
                (inp - cached) * self.pricing.input_per_1m / 1e6
                + out * self.pricing.output_per_1m / 1e6
                + cached * cached_rate / 1e6
                + cache_creation * creation_rate / 1e6
            )
        return {
            "baseline": round(baseline, 6),
            "actual": round(actual, 6),
            "ratio": round(actual / baseline, 4) if baseline else 1.0,
        }

    def aggregate(self, results: list[ProbeResult]) -> dict[str, float]:
        total_baseline = sum(r.costs.get("baseline", 0.0) for r in results)
        total_actual = sum(r.costs.get("actual", 0.0) for r in results)
        total_input = sum(r.tokens.get("input", 0) for r in results)
        total_cached = sum(r.tokens.get("cached", 0) for r in results)
        return {
            "baseline_cny": round(total_baseline, 4),
            "actual_cny": round(total_actual, 4),
            "overall_ratio": round(total_actual / total_baseline, 4) if total_baseline else 1.0,
            "cache_hit_rate": round(total_cached / total_input, 4) if total_input else 0.0,
        }
