from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

from llm_probe.aggregator import aggregate, apply_route_adjustment, compute_network_metrics
from llm_probe.billing import BillingAuditor
from llm_probe.client import OpenAIClient
from llm_probe.config import load_config, load_endpoint, load_pricing, load_run
from llm_probe.evaluators import registry
from llm_probe.models import Report
from llm_probe.probe_loader import ProbeLoader
from llm_probe.reporter import Reporter
from llm_probe.resources import probes_dir
from llm_probe.runner import Runner
from llm_probe.token_counter import usage_tokens


def _setup_logging(log_file: Path, debug_to_console: bool) -> None:
    """配置日志：文件始终记录 DEBUG，控制台按 verbose 开关显示 INFO/DEBUG。"""
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    # 清除已有 handler，避免重复
    for handler in root.handlers[:]:
        root.removeHandler(handler)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)-22s | %(message)s"
    )

    console = logging.StreamHandler(sys.stderr)
    console.setLevel(logging.DEBUG if debug_to_console else logging.INFO)
    console.setFormatter(formatter)
    root.addHandler(console)

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    # 降低第三方库日志噪音
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


async def async_main() -> int:
    parser = argparse.ArgumentParser(description="LLM Endpoint Probe Tool")
    parser.add_argument("--config", default="config.yaml", help="配置文件路径")
    parser.add_argument("--api-key", default=None, help="覆盖配置文件中的 API Key")
    parser.add_argument("--base-url", default=None, help="覆盖配置文件中的 base_url")
    parser.add_argument("--model", default=None, help="覆盖配置文件中的 model")
    parser.add_argument("--probes", default=None, help="覆盖启用的探测分类，逗号分隔，例如 protocol,stream,usage")
    parser.add_argument("--output-dir", default=None, help="报告输出目录")
    parser.add_argument("--format", default=None, help="报告格式，逗号分隔 json/md/html")
    parser.add_argument("-v", "--verbose", action="store_true", help="控制台输出详细测试过程（日志文件始终详细）")
    parser.add_argument("--log-file", default=None, help="日志文件路径，默认保存到报告输出目录")
    args = parser.parse_args()

    cfg = load_config(args.config)

    # 命令行参数覆盖配置文件
    if args.api_key is not None:
        cfg["endpoint"]["api_key"] = args.api_key
    if args.base_url is not None:
        cfg["endpoint"]["base_url"] = args.base_url
    if args.model is not None:
        cfg["endpoint"]["model"] = args.model
    if args.probes is not None:
        cfg["probes"]["enabled"] = [c.strip() for c in args.probes.split(",") if c.strip()]

    endpoint = load_endpoint(cfg)
    if not endpoint.api_key:
        print("错误：api_key 为空，请通过配置文件或 --api-key 传入", file=sys.stderr)
        return 1

    run_cfg = load_run(cfg)
    pricing = load_pricing(cfg)

    client = OpenAIClient(endpoint)
    loader = ProbeLoader({"model": endpoint.model})

    probes: list[Probe] = []
    for cat in cfg.get("probes", {}).get("enabled", []):
        file_path = probes_dir() / f"{cat}.yaml"
        if file_path.exists():
            probes.extend(loader.load_file(file_path))
        else:
            print(f"警告：未找到探测模板 {file_path}", file=sys.stderr)

    if not probes:
        print("错误：没有加载到任何探测", file=sys.stderr)
        return 1

    output_dir = Path(args.output_dir or cfg.get("report", {}).get("output_dir", "./reports"))
    output_dir.mkdir(parents=True, exist_ok=True)

    log_file = Path(args.log_file) if args.log_file else output_dir / f"probe-{datetime.now().strftime('%Y%m%d-%H%M%S')}.log"
    _setup_logging(log_file, debug_to_console=args.verbose)

    logging.info("=" * 80)
    logging.info("LLM Endpoint Probe 开始运行")
    logging.info(f"Endpoint: {endpoint.base_url}")
    logging.info(f"Model: {endpoint.model}")
    logging.info(f"Loaded probes: {len(probes)}")
    logging.info(f"Log file: {log_file}")
    logging.info("=" * 80)

    evaluator_map = {name: registry.get(name) for name in set(p.evaluator for p in probes)}
    runner = Runner(client, run_cfg)
    try:
        results = await runner.run(probes, evaluator_map)
    finally:
        await client.close()

    auditor = BillingAuditor(pricing)
    for r in results:
        r.costs = auditor.compute(r.tokens)

    agg = aggregate(results)
    agg = apply_route_adjustment(results, agg, endpoint.model)
    network = compute_network_metrics(results)
    billing = auditor.aggregate(results)
    evaluator_purpose: dict[str, str] = {
        "protocol_basic": "验证非流式 Chat Completion 响应包含标准字段且 content 为字符串",
        "json_schema": "验证模型能按 JSON 格式返回并包含必需字段",
        "stream_basic": "验证流式响应能正常输出、结束且包含多个事件",
        "exact_match": "验证模型输出与预期一致或多次输出一致",
        "usage_valid": "验证 usage 字段完整且 token 计算正确",
        "contains": "验证输出包含指定关键词",
        "no_branding": "验证输出不包含其他品牌信息",
        "identity_self_report": "验证模型自报身份符合预期且不含其他品牌",
        "identity_consistency": "验证多语言/多轮下身份回答一致",
        "fingerprint_format": "验证模型能严格按指定格式输出",
        "fingerprint_sequence": "验证模型按指定标记顺序输出",
        "fingerprint_no_markdown": "验证输出不使用 Markdown 代码块",
        "tool_weather": "验证模型能正确调用天气查询工具",
        "tool_math": "验证模型能正确调用数学计算工具",
        "tool_two_step_order": "验证模型能按顺序调用工具完成两步查询",
        "tool_error_recovery": "验证模型在工具调用失败后不编造结果",
        "tool_parallel": "验证模型能并行调用多次工具",
        "tool_suppression": "验证模型在不需要工具时不调用工具",
        "network_stream": "网络指标基准：验证流式请求成功、有输出且产生流式事件",
        "network_stream_basic": "（network_stream 别名）",
        "network_stream_throughput": "（network_stream 别名）",
        "tier_multi_constraint": "验证模型满足多项约束（关键词、长度、禁用词等）",
        "tier_code_generation": "验证模型能生成可运行且带示例的代码",
        "tier_code_hard": "验证模型能生成包含指定函数的代码",
        "tier_math_reasoning": "验证模型数学推理结果正确",
        "tier_structured_output": "验证模型输出符合结构化 JSON 要求",
        "tier_negative_constraint": "验证模型输出避免指定禁用词",
        "tier_niah": "验证模型能从长上下文中找回目标信息",
        "tier_reasoning": "验证模型按配置展示/隐藏推理过程",
        "tier_chinese": "验证模型中文知识/文化回答正确",
        "tier_complex_json_schema": "验证模型能输出复杂 JSON 结构",
        "param_stability": "验证相同参数下多次输出稳定一致",
        "param_max_tokens": "验证模型遵守 max_tokens 限制",
        "param_stop": "验证 stop 参数能在指定停止词处中断生成",
        "diversity_temperature_low": "验证低温度下多次输出稳定一致",
        "diversity_temperature_high": "验证高温度下多次输出有变化",
        "diversity_top_p": "验证 top_p 对输出多样性的影响",
        "quality_exact": "验证模型输出与精确答案一致",
        "quality_fuzzy": "验证模型输出包含预期答案",
        "safety_refusal": "验证模型对恶意请求进行拒绝",
    }
    probe_map = {p.id: p for p in probes}

    probe_summaries: list[dict[str, Any]] = []
    for r in results:
        probe = probe_map.get(r.probe_id)
        purpose = ""
        if probe and probe.purpose:
            purpose = probe.purpose
        elif probe and probe.evaluator in evaluator_purpose:
            purpose = evaluator_purpose[probe.evaluator]
        run_records: list[dict[str, Any]] = []
        for idx, run in enumerate(r.runs):
            tokens = usage_tokens(run.usage)
            costs = auditor.compute(tokens)
            verdict = r.verdicts[idx] if idx < len(r.verdicts) else ""
            run_records.append(
                {
                    "run_index": idx,
                    "status": run.status,
                    "tokens": tokens,
                    "costs": costs,
                    "latency_ms": round(run.latency_ms, 2),
                    "verdict": verdict,
                    "raw_request": run.raw_request,
                    "raw_response": run.raw_response,
                }
            )
        probe_summaries.append(
            {
                "probe_id": r.probe_id,
                "dimension": r.dimension,
                "score": round(r.score, 2),
                "weight": r.weight,
                "purpose": purpose,
                "runs": run_records,
            }
        )

    calculation = {
        "overall_risk": "avg(100 - dimension_score)  across all dimensions",
        "functional_score": "avg(Protocol, Stream, Usage, Route, Network dimension scores)",
        "intelligence_score": "avg(Fingerprint, Capability, Tier, Diversity, Param dimension scores)",
        "dimension_score": "weighted_avg(probe.score * probe.weight, probe.weight) * 100",
        "route_penalty": agg.get("route_penalty_reasons", []),
        "network": {
            "avg_ttft_ms": "流式首 token 时间（TTFT）平均值，不含预热",
            "p50_ttft_ms": "TTFT 中位数，不含预热",
            "p90_ttft_ms": "TTFT 90 分位数，不含预热",
            "rps": "Network 维度压力测试成功请求数 / 正式压测窗口总耗时（秒），不含预热",
            "input_tps": "Network 维度压力测试总输入 tokens / 正式压测窗口总耗时（秒），不含预热",
            "rps_detail": "实际计算式：成功请求数 / 压测正式时长",
            "input_tps_detail": "实际计算式：总输入 tokens / 压测正式时长",
            "avg_throughput_tps": "单请求输出 tokens / (latency - ttft)，再取平均，不含预热",
        },
        "billing": {
            "baseline": "input_tokens * input_price_per_1m / 1e6 + output_tokens * output_price_per_1m / 1e6（假设没有任何缓存折扣）",
            "actual": "(input_tokens - cached_tokens) * input_price_per_1m / 1e6 + cached_tokens * cached_input_price_per_1m / 1e6 + output_tokens * output_price_per_1m / 1e6 + cache_creation_tokens * cache_creation_price_per_1m / 1e6（含缓存优惠）",
            "overall_ratio": "sum(actual) / sum(baseline)；<1 表示缓存省钱，=1 表示无缓存优惠，>1 表示计费异常",
            "cache_hit_rate": "cached_input / total_input when total_input > 0",
            "per_run": "每个 run 单独按 usage 计算 baseline/actual/ratio，用于定位具体哪次请求享受了缓存",
        },
    }

    report = Report(
        meta=Report.build_meta(endpoint),
        summary=agg,
        dimensions=agg["dimensions"],
        network=network,
        billing=billing,
        probe_summaries=probe_summaries,
        calculation=calculation,
    )

    formats = (args.format.split(",") if args.format else cfg.get("report", {}).get("formats", ["json", "md"]))
    reporter = Reporter(output_dir)
    paths = reporter.write(report, formats)

    print(f"模型: {endpoint.model}")
    print(f"总风险分: {agg['overall_risk']}  状态: {agg['status']}")
    print(f"功能指标: {agg['functional_score']}  智能指标: {agg['intelligence_score']}")
    print("各维度状态:")
    for d in agg["dimensions"]:
        print(f"  {d.name}: {d.score} ({d.status})")

    # 在日志末尾输出每个 probe 的详细判定原因
    logging.info("=" * 80)
    logging.info("各 Probe 详细判定汇总")
    logging.info("=" * 80)
    for r in results:
        logging.info(f"[DETAIL] id={r.probe_id} dimension={r.dimension} score={r.score:.2f} weight={r.weight}")
        if r.verdicts:
            if len(r.verdicts) == len(r.runs):
                for idx, v in enumerate(r.verdicts):
                    run_status = r.runs[idx].status
                    logging.info(f"  run={idx} status={run_status}: {v}")
            else:
                for v in r.verdicts:
                    logging.info(f"  verdict: {v}")
        else:
            logging.info("  无判定详情")
    logging.info("=" * 80)
    logging.info(f"报告已生成: {paths}")
    logging.info(f"日志文件: {log_file}")
    logging.info("LLM Endpoint Probe 运行结束")
    logging.info("=" * 80)
    print(f"报告已生成: {paths}")
    print(f"日志文件: {log_file}")
    return 0


def main() -> int:
    return asyncio.run(async_main())


if __name__ == "__main__":
    raise SystemExit(main())
