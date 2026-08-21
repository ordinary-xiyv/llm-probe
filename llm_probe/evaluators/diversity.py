from __future__ import annotations

from difflib import SequenceMatcher

from llm_probe.evaluators.registry import registry, result, verdict
from llm_probe.models import Probe, ProbeRun


# 一致性判定放宽：允许输出间最低相似度在 10% 以内（即 >= 0.9）
CONSISTENCY_SIMILARITY_THRESHOLD = 0.9

# 稳定性进一步放宽：允许存在一个较低相似度的响应，用平均相似度 >= 0.8 判定
STABILITY_SIMILARITY_THRESHOLD = 0.8


def _avg_similarity(outputs: list[str]) -> float:
    """计算输出列表两两之间的平均相似度。"""
    sims = []
    for i in range(len(outputs)):
        for j in range(i + 1, len(outputs)):
            sims.append(SequenceMatcher(None, outputs[i], outputs[j]).ratio())
    return sum(sims) / len(sims) if sims else 0.0


def _success_outputs(runs: list[ProbeRun]) -> list[str]:
    return [r.output for r in runs if r.status == "success" and r.output is not None]


@registry.register("diversity_temperature_low")
def eval_diversity_temperature_low(runs: list[ProbeRun], probe: Probe) -> float:
    """低 temperature 下多次输出应稳定一致。"""
    outputs = _success_outputs(runs)
    if len(outputs) < 2:
        return result(0.0, verdict(False, "成功 run 少于 2 次，无法评估低温度稳定性"))
    avg_sim = _avg_similarity(outputs)
    consistent = avg_sim >= STABILITY_SIMILARITY_THRESHOLD
    score = 1.0 if consistent else 0.0
    reason = verdict(
        consistent,
        f"低 temperature 多次输出平均相似度 {avg_sim:.2f}"
        f"{' >=' if consistent else ' <'} {STABILITY_SIMILARITY_THRESHOLD}",
    )
    return result(score, reason)


@registry.register("diversity_temperature_high")
def eval_diversity_temperature_high(runs: list[ProbeRun], probe: Probe) -> float:
    """高 temperature 下多次输出应有差异。"""
    outputs = _success_outputs(runs)
    if len(outputs) < 2:
        return result(0.0, verdict(False, "成功 run 少于 2 次，无法评估高温度变化性"))
    varied = len(set(outputs)) > 1
    score = 1.0 if varied else 0.0
    reason = verdict(varied, f"高 temperature 输出{'存在差异' if varied else '完全一致'}: {outputs[0][:80]}...")
    return result(score, reason)


@registry.register("diversity_top_p")
def eval_diversity_top_p(runs: list[ProbeRun], probe: Probe) -> float:
    """top_p 低时输出应更相似；高时变化更大。通过平均相似度与阈值比较。"""
    outputs = _success_outputs(runs)
    if len(outputs) < 2:
        return result(0.0, verdict(False, "成功 run 少于 2 次，无法评估 top_p 变化性"))
    avg_sim = _avg_similarity(outputs)
    mode = probe.extra.get("mode", "high")
    if mode == "low":
        score = 1.0 if avg_sim >= CONSISTENCY_SIMILARITY_THRESHOLD else 0.0
        reason = verdict(
            score == 1.0,
            f"低 top_p 输出平均相似度 {avg_sim:.2f}"
            f"{' >=' if score else ' <'} {CONSISTENCY_SIMILARITY_THRESHOLD}",
        )
    else:
        score = 1.0 if avg_sim < 0.95 else 0.0
        reason = verdict(score == 1.0, f"高 top_p 输出平均相似度 {avg_sim:.2f}{' < 0.95' if score else ' >= 0.95'}")
    return result(score, reason)
