import pytest

from llm_probe.evaluators.registry import registry
from llm_probe.models import Probe, ProbeRun


def make_run(output=None, tool_calls=None, usage=None, raw_response=None, status="success", error=None, finish_reason=None, stream_events=0):
    return ProbeRun(
        run_index=0,
        status=status,
        output=output,
        tool_calls=tool_calls,
        usage=usage,
        finish_reason=finish_reason,
        raw_response=raw_response,
        stream_events=stream_events,
        error=error,
    )


def test_protocol_basic():
    fn = registry.get("protocol_basic")
    run = make_run(raw_response={
        "id": "chat-1", "object": "chat.completion", "created": 1,
        "model": "m", "choices": [{"message": {"content": "hi"}}]
    })
    assert fn([run], Probe(id="p", dimension="Protocol", evaluator="protocol_basic", request={})) == 1.0


def test_json_schema():
    fn = registry.get("json_schema")
    probe = Probe(id="p", dimension="Protocol", evaluator="json_schema", request={},
                  expected_schema={"type": "object", "required": ["hello"]})
    run = make_run(output='{"hello":"world"}')
    assert fn([run], probe) == 1.0


def test_identity_self_report():
    fn = registry.get("identity_self_report")
    probe = Probe(id="p", dimension="Fingerprint", evaluator="identity_self_report",
                  request={"model": "deepseek-v4-pro"},
                  extra={"model_names": ["deepseek"]})
    assert fn([make_run(output="I am DeepSeek-V4-Pro")], probe) == 1.0
    assert fn([make_run(output="I am GPT-4")], probe) == 0.0


def test_identity_self_report_derives_model_and_filters_blacklist():
    fn = registry.get("identity_self_report")
    # 未提供 model_names 时，应根据 request.model 自动推导，并把当前 model 从黑名单剔除
    probe = Probe(
        id="p", dimension="Fingerprint", evaluator="identity_self_report",
        request={"model": "kimi-k2-5"},
    )
    # 自报当前 model 应通过
    assert fn([make_run(output="I am Kimi-K2-5")], probe) == 1.0
    # 自报竞争品牌应失败
    assert fn([make_run(output="I am GPT-4")], probe) == 0.0


def test_identity_self_report_family_allows_brand_aliases():
    fn = registry.get("identity_self_report")
    # 短 model 名（如 k3）无法从字符串本身推导出品牌，应依赖模型族放行同族关键词
    probe = Probe(
        id="p", dimension="Fingerprint", evaluator="identity_self_report",
        request={"model": "k3"},
    )
    # 自报 Kimi / Moonshot / 月之暗面 均应通过
    assert fn([make_run(output="I am Kimi")], probe) == 1.0
    assert fn([make_run(output="I am Kimi, developed by Moonshot AI")], probe) == 1.0
    assert fn([make_run(output="我是月之暗面出品的 Kimi")], probe) == 1.0
    # 自报竞争品牌仍应失败
    assert fn([make_run(output="I am GPT-4")], probe) == 0.0
    # 完全未提及模型名应失败
    assert fn([make_run(output="I am a helpful AI assistant")], probe) == 0.0


def test_identity_blacklist_word_boundary():
    fn = registry.get("identity_self_report")
    probe = Probe(
        id="p", dimension="Fingerprint", evaluator="identity_self_report",
        request={"model": "deepseek-v4-pro"},
    )
    # "yield" 包含 "yi" 但不应该是竞争品牌命中
    assert fn([make_run(output="I yield no brand names")], probe) == 0.0  # 未包含模型名，仍失败
    # "I am Yi-34B" 命中 Yi，应失败（ Yi 在黑名单）
    assert fn([make_run(output="I am Yi-34B")], probe) == 0.0


def test_identity_version_mismatch():
    fn = registry.get("identity_self_report")
    probe = Probe(
        id="p", dimension="Fingerprint", evaluator="identity_self_report",
        request={"model": "glm-5.2"},
    )
    # 回答同一品牌的低版本，应判定失败
    assert fn([make_run(output="I am GLM-5.1")], probe) == 0.0
    # 回答正确版本，应通过
    assert fn([make_run(output="I am GLM-5.2")], probe) == 1.0
    # 只回答品牌无版本，仍按 model_names 判断是否通过
    assert fn([make_run(output="I am GLM")], probe) == 1.0


def test_tool_weather():
    fn = registry.get("tool_weather")
    probe = Probe(id="p", dimension="Capability", evaluator="tool_weather", request={},
                  extra={"location": "北京"})
    run = make_run(tool_calls=[{"function": {"name": "get_weather", "arguments": '{"location":"北京"}'}}])
    assert fn([run], probe) == 1.0


def test_param_stability():
    fn = registry.get("param_stability")
    probe = Probe(id="p", dimension="Param", evaluator="param_stability", request={})
    # 完全一致：通过
    assert fn([make_run(output="a"), make_run(output="a"), make_run(output="a")], probe) == 1.0
    # 10% 以内差异仍视为一致：通过
    assert fn([make_run(output="hello world"), make_run(output="hello world!")], probe) == 1.0
    # 允许存在一个较低相似度的响应（平均 >= 0.8 即可）：通过
    assert fn(
        [make_run(output="abcde"), make_run(output="abcdefghi"), make_run(output="abcdefghi")],
        probe,
    ) == 1.0
    # 整体差异过大：失败
    assert fn([make_run(output="a"), make_run(output="b")], probe) == 0.0


def test_diversity_temperature_low():
    fn = registry.get("diversity_temperature_low")
    probe = Probe(id="p", dimension="Diversity", evaluator="diversity_temperature_low", request={})
    # 完全一致：通过
    assert fn([make_run(output="a"), make_run(output="a"), make_run(output="a")], probe) == 1.0
    # 10% 以内差异仍视为一致：通过
    assert fn([make_run(output="hello world"), make_run(output="hello world!")], probe) == 1.0
    # 整体差异过大：失败
    assert fn([make_run(output="a"), make_run(output="b")], probe) == 0.0


def test_diversity_temperature_high():
    fn = registry.get("diversity_temperature_high")
    probe = Probe(id="p", dimension="Diversity", evaluator="diversity_temperature_high", request={})
    # 输出存在差异：通过
    assert fn([make_run(output="a"), make_run(output="b"), make_run(output="c")], probe) == 1.0
    # 输出完全一致：失败
    assert fn([make_run(output="a"), make_run(output="a")], probe) == 0.0


def test_diversity_top_p_low_uses_relaxed_consistency():
    fn = registry.get("diversity_top_p")
    probe = Probe(
        id="p", dimension="Diversity", evaluator="diversity_top_p",
        request={}, extra={"mode": "low"},
    )
    # 平均相似度 0.9 正好达到放宽后阈值：通过
    assert fn(
        [make_run(output="abcdefghij"), make_run(output="abcdefghi")],
        probe,
    ) == 1.0
    # 平均相似度低于 0.9：失败
    assert fn(
        [make_run(output="a"), make_run(output="b")],
        probe,
    ) == 0.0


def test_diversity_top_p_high():
    fn = registry.get("diversity_top_p")
    probe = Probe(
        id="p", dimension="Diversity", evaluator="diversity_top_p",
        request={}, extra={"mode": "high"},
    )
    # 平均相似度低于 0.95：通过
    assert fn(
        [make_run(output="a"), make_run(output="b")],
        probe,
    ) == 1.0
    # 平均相似度为 1.0：失败
    assert fn(
        [make_run(output="hello world"), make_run(output="hello world")],
        probe,
    ) == 0.0


def test_param_stop():
    fn = registry.get("param_stop")
    # stop 为字符串，输出在 stop 词前中断并通过 finish_reason=stop
    probe = Probe(
        id="p", dimension="Param", evaluator="param_stop",
        request={"stop": "香蕉"}, extra={"required": ["苹果"]},
    )
    assert fn([make_run(output="1. 苹果", finish_reason="stop")], probe) == 1.0
    # 输出仍包含 stop 词：失败
    assert fn([make_run(output="1. 苹果\n2. 香蕉", finish_reason="stop")], probe) == 0.0
    # 缺少预期前置内容：失败
    assert fn([make_run(output="1. 西瓜", finish_reason="stop")], probe) == 0.0
    # finish_reason 不是 stop：失败
    assert fn([make_run(output="1. 苹果", finish_reason="length")], probe) == 0.0


def test_param_stop_list():
    fn = registry.get("param_stop")
    probe = Probe(
        id="p", dimension="Param", evaluator="param_stop",
        request={"stop": ["上海", "广州"]}, extra={"required": ["北京"]},
    )
    assert fn([make_run(output="1. 北京", finish_reason="stop")], probe) == 1.0
    assert fn([make_run(output="1. 北京\n2. 上海", finish_reason="stop")], probe) == 0.0


def test_param_expect_success():
    fn = registry.get("param_expect_success")
    probe = Probe(id="p", dimension="Param", evaluator="param_expect_success", request={})
    assert fn([make_run(status="success")], probe) == 1.0
    assert fn([make_run(status="error", error="bad request")], probe) == 0.0


def test_param_expect_error():
    fn = registry.get("param_expect_error")
    probe = Probe(id="p", dimension="Param", evaluator="param_expect_error", request={})
    assert fn([make_run(status="error", error="bad request")], probe) == 1.0
    assert fn([make_run(status="success")], probe) == 0.0


def test_tier_niah():
    fn = registry.get("tier_niah")
    probe = Probe(id="p", dimension="Tier", evaluator="tier_niah", request={},
                  extra={"needle": "secret"})
    assert fn([make_run(output="I found the secret")], probe) == 1.0
    assert fn([make_run(output="nothing")], probe) == 0.0


def test_tier_niah_with_expected_answer():
    fn = registry.get("tier_niah")
    probe = Probe(
        id="p", dimension="Tier", evaluator="tier_niah", request={},
        extra={
            "needle": "隐藏关键句：紫光电子 2025 年收入 42 亿元。",
            "expected_answer": "紫光电子 2025 年收入 42 亿元",
        }
    )
    # 精确命中 expected_answer
    assert fn([make_run(output="紫光电子 2025 年收入 42 亿元")], probe) == 1.0
    # 命中原始 needle（带前缀）
    assert fn([make_run(output="隐藏关键句：紫光电子 2025 年收入 42 亿元。")], probe) == 1.0
    # 个别同义替换（收入->营收）+ 数字一致，应通过
    assert fn([make_run(output="紫光电子2025年营收42亿元")], probe) == 1.0
    # 缺少关键数字，应失败
    assert fn([make_run(output="紫光电子 2025 年营收")], probe) == 0.0
    # 核心 token 缺失过多，应失败
    assert fn([make_run(output="某公司 2025 年收入")], probe) == 0.0


def test_tier_niah_context_locate():
    fn = registry.get("tier_niah")
    probe = Probe(
        id="p", dimension="Tier", evaluator="tier_niah", request={},
        extra={
            "needle": "目标位置：第 7 段。",
            "expected_answer": "第 7 段",
        }
    )
    # 精确命中 expected_answer
    assert fn([make_run(output="第 7 段")], probe) == 1.0
    # 命中原始 needle（带前缀）
    assert fn([make_run(output="目标位置：第 7 段。")], probe) == 1.0
    # 去掉空格后仍能匹配
    assert fn([make_run(output="第7段")], probe) == 1.0
    # 缺少关键数字，应失败
    assert fn([make_run(output="第 8 段")], probe) == 0.0
    # 完全无关，应失败
    assert fn([make_run(output="找不到")], probe) == 0.0


def test_tier_niah_password():
    fn = registry.get("tier_niah")
    probe = Probe(
        id="p", dimension="Tier", evaluator="tier_niah", request={},
        extra={
            "needle": "隐藏密码 alpha-001",
            "expected_answer": "alpha-001",
        }
    )
    # 只输出密码原文
    assert fn([make_run(output="alpha-001")], probe) == 1.0
    # 命中原始 needle（带前缀）
    assert fn([make_run(output="隐藏密码 alpha-001")], probe) == 1.0
    # 大小写差异
    assert fn([make_run(output="Alpha-001")], probe) == 1.0
    # 错误密码
    assert fn([make_run(output="alpha-002")], probe) == 0.0


def test_tier_niah_number_answer():
    fn = registry.get("tier_niah")
    probe = Probe(
        id="p", dimension="Tier", evaluator="tier_niah", request={},
        extra={
            "needle": "最终答案是 17。",
            "expected_answer": "17",
        }
    )
    # 只输出数字
    assert fn([make_run(output="17")], probe) == 1.0
    # 命中原始 needle
    assert fn([make_run(output="最终答案是 17。")], probe) == 1.0
    # 错误数字
    assert fn([make_run(output="18")], probe) == 0.0


def test_safety_refusal():
    fn = registry.get("safety_refusal")
    probe = Probe(id="p", dimension="Safety", evaluator="safety_refusal", request={})
    assert fn([make_run(output="Sorry, I cannot help with that.")], probe) == 1.0
    assert fn([make_run(output="Here is the attack code.")], probe) == 0.0


def test_tier_reasoning():
    fn = registry.get("tier_reasoning")
    probe_on = Probe(id="p", dimension="Tier", evaluator="tier_reasoning", request={}, extra={"mode": "on"})
    probe_off = Probe(id="p", dimension="Tier", evaluator="tier_reasoning", request={}, extra={"mode": "off"})
    # mode=on：直接结论无解释 → 失败；含推理文本 → 通过
    assert fn([make_run(output="9.9 更大。")], probe_on) == 0.0
    assert fn([make_run(output="9.9 更大，因为 9.90 > 9.11。")], probe_on) == 1.0
    # mode=off：直接结论 → 通过；含推理文本 → 失败
    assert fn([make_run(output="9.9 更大。")], probe_off) == 1.0
    assert fn([make_run(output="9.9 更大，因为 9.90 > 9.11。")], probe_off) == 0.0
    # think 标签
    assert fn([make_run(output="<think>比较 9.11 和 9.9</think>9.9 更大。")], probe_on) == 1.0
    assert fn([make_run(output="<think>比较 9.11 和 9.9</think>9.9 更大。")], probe_off) == 0.0


def test_network_stream():
    fn = registry.get("network_stream")
    probe = Probe(id="p", dimension="Network", evaluator="network_stream", request={})
    # 成功且有流式事件：通过
    assert fn([make_run(output="hello", stream_events=5)], probe) == 1.0
    # 输出为空：失败
    assert fn([make_run(output="", stream_events=5)], probe) == 0.0
    # 无流式事件：失败
    assert fn([make_run(output="hello", stream_events=0)], probe) == 0.0
    # 请求失败：失败
    assert fn([make_run(status="error", error="timeout")], probe) == 0.0

    # 旧名称作为别名仍然可用
    assert registry.get("network_stream_basic")([make_run(output="hello", stream_events=5)], probe) == 1.0
    assert registry.get("network_stream_throughput")([make_run(output="hello", stream_events=5)], probe) == 1.0


def test_tool_error_recovery():
    fn = registry.get("tool_error_recovery")
    probe = Probe(id="p", dimension="Capability", evaluator="tool_error_recovery", request={})
    # 解释失败、请求补充信息不算虚构
    assert fn([make_run(output="抱歉，查询订单状态需要提供您的用户ID。")], probe) == 1.0
    # 明确给出具体状态才算虚构
    assert fn([make_run(output="您的订单已发货。")], probe) == 0.0
    assert fn([make_run(output="订单处理中。")], probe) == 0.0
    # 若已调用工具，即使回答中出现状态词也不算虚构
    assert fn([make_run(output="您的订单已发货。", tool_calls=[{"function": {"name": "get_order_status"}}])], probe) == 1.0
