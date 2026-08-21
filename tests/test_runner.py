import asyncio

import pytest

from llm_probe.evaluators import registry
from llm_probe.models import EndpointConfig, Probe, RunConfig
from llm_probe.runner import Runner


class FakeClientReasoning:
    """模拟非流式响应只有 reasoning 字段的场景。"""

    def __init__(self):
        self.cfg = EndpointConfig(base_url="http://fake", api_key="x", model="m")

    async def chat(self, payload):
        return {
            "data": {
                "id": "1", "object": "chat.completion", "created": 1, "model": "m",
                "choices": [{"message": {"reasoning": "thinking..."}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
            },
            "latency_ms": 100, "ttft_ms": 50, "events": [],
        }

    async def chat_stream(self, payload):
        raise NotImplementedError

    async def close(self):
        pass


class FakeClient:
    def __init__(self):
        self.cfg = EndpointConfig(base_url="http://fake", api_key="x", model="m")

    async def chat(self, payload):
        content = "hello"
        if payload.get("response_format", {}).get("type") == "json_object":
            content = '{"hello":"world"}'
        return {
            "data": {
                "id": "1", "object": "chat.completion", "created": 1, "model": "m",
                "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
            },
            "latency_ms": 100, "ttft_ms": 50, "events": [],
        }

    async def chat_stream(self, payload):
        return {
            "content": "hi there",
            "events": ['{"choices":[{"delta":{"content":"hi"}}]}'],
            "finish_reason": "stop",
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
            "latency_ms": 120, "ttft_ms": 60,
        }

    async def close(self):
        pass


@pytest.mark.asyncio
async def test_runner_protocol_and_json():
    client = FakeClient()
    runner = Runner(client, RunConfig(concurrency=1))
    probes = [
        Probe(id="protocol-basic", dimension="Protocol", repeat=2, evaluator="protocol_basic", request={}),
        Probe(id="protocol-json-echo", dimension="Protocol", repeat=2, evaluator="json_schema",
              request={}, response_format={"type": "json_object"},
              expected_schema={"type": "object", "required": ["hello"]}),
    ]
    evaluator_map = {p.evaluator: registry.get(p.evaluator) for p in probes}
    results = await runner.run(probes, evaluator_map)
    assert len(results) == 2
    assert results[0].score == 1.0
    assert results[1].score == 1.0
    assert results[0].tokens["input"] == 10
    assert results[0].tokens["output"] == 4


@pytest.mark.asyncio
async def test_runner_non_stream_reasoning_fallback():
    """非流式响应 message 只有 reasoning 字段时，output 应取 reasoning。"""
    client = FakeClientReasoning()
    runner = Runner(client, RunConfig(concurrency=1))
    probes = [Probe(id="reasoning-test", dimension="Protocol", repeat=1, evaluator="protocol_basic", request={})]
    evaluator_map = {p.evaluator: registry.get(p.evaluator) for p in probes}
    results = await runner.run(probes, evaluator_map)
    assert len(results) == 1
    assert results[0].runs[0].output == "thinking..."


class FakeClientStreamPressure:
    """模拟流式压力测试：记录调用次数，所有请求并发返回。"""

    def __init__(self):
        self.cfg = EndpointConfig(base_url="http://fake", api_key="x", model="m")
        self.call_count = 0

    async def chat_stream(self, payload):
        self.call_count += 1
        # 极小延迟，模拟真实异步 IO 但不拖慢测试
        await asyncio.sleep(0.001)
        return {
            "content": "hi",
            "events": ['{"choices":[{"delta":{"content":"hi"}}]}'],
            "finish_reason": "stop",
            "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
            "latency_ms": 1, "ttft_ms": 0.5,
        }

    async def close(self):
        pass


class FakeClientSlowStream:
    """模拟慢流式响应，用于验证压测在 drain_timeout 后强制结束。"""

    def __init__(self, sleep_s: float = 0.2):
        self.cfg = EndpointConfig(base_url="http://fake", api_key="x", model="m")
        self.call_count = 0
        self.sleep_s = sleep_s

    async def chat_stream(self, payload):
        self.call_count += 1
        await asyncio.sleep(self.sleep_s)
        return {
            "content": "hi",
            "events": ['{"choices":[{"delta":{"content":"hi"}}]}'],
            "finish_reason": "stop",
            "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
            "latency_ms": self.sleep_s * 1000, "ttft_ms": 50,
        }

    async def close(self):
        pass


class FakeClientTwoStep:
    """模拟两步工具调用：第一次 get_user_id，第二次 get_order_status，第三次最终回答。"""

    def __init__(self):
        self.cfg = EndpointConfig(base_url="http://fake", api_key="x", model="m")
        self._step = 0

    async def chat(self, payload):
        self._step += 1
        if self._step == 1:
            return {
                "data": {
                    "id": "1", "object": "chat.completion", "created": 1, "model": "m",
                    "choices": [
                        {
                            "message": {
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_user_1",
                                        "type": "function",
                                        "function": {"name": "get_user_id", "arguments": '{"name":"张三"}'},
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                },
                "latency_ms": 100, "ttft_ms": 50, "events": [],
            }
        if self._step == 2:
            return {
                "data": {
                    "id": "2", "object": "chat.completion", "created": 2, "model": "m",
                    "choices": [
                        {
                            "message": {
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_order_1",
                                        "type": "function",
                                        "function": {"name": "get_order_status", "arguments": '{"user_id":"user_123"}'},
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
                },
                "latency_ms": 120, "ttft_ms": 60, "events": [],
            }
        return {
            "data": {
                "id": "3", "object": "chat.completion", "created": 3, "model": "m",
                "choices": [
                    {
                        "message": {"content": "张三的订单已发货。"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 25, "completion_tokens": 8, "total_tokens": 33},
            },
            "latency_ms": 80, "ttft_ms": 40, "events": [],
        }

    async def chat_stream(self, payload):
        raise NotImplementedError

    async def close(self):
        pass


@pytest.mark.asyncio
async def test_runner_pressure_mode_with_warmup():
    """pressure 配置按并发/RPS/时长/预热执行，正式请求才参与评分。"""
    client = FakeClientStreamPressure()
    runner = Runner(client, RunConfig(concurrency=10))
    probe = Probe(
        id="pressure-test",
        dimension="Network",
        repeat=1,
        evaluator="network_stream",
        request={"stream": True},
        extra={
            "pressure": {
                "concurrency": 3,
                "rps": 100,
                "duration": 0.3,
                "warmup": 0.1,
            }
        },
    )
    evaluator_map = {probe.evaluator: registry.get(probe.evaluator)}
    results = await runner.run([probe], evaluator_map)
    assert len(results) == 1
    result = results[0]
    assert result.score == 1.0
    assert result.pressure_start_ms is not None
    assert result.pressure_end_ms is not None
    assert result.pressure_end_ms >= result.pressure_start_ms
    assert len(result.runs) > 0
    assert any(r.warmup for r in result.runs)
    assert any(not r.warmup for r in result.runs)
    # 正式请求数应大于 0 且参与评分
    formal_runs = [r for r in result.runs if not r.warmup]
    assert len(formal_runs) > 0


@pytest.mark.asyncio
async def test_runner_pressure_mode_bounded_duration():
    """压测注入结束后应在 drain_timeout 内强制结束，不会无限等待队列排空。"""
    client = FakeClientSlowStream(sleep_s=0.5)
    runner = Runner(client, RunConfig(concurrency=10))
    probe = Probe(
        id="pressure-slow",
        dimension="Network",
        repeat=1,
        evaluator="network_stream",
        request={"stream": True},
        extra={
            "pressure": {
                "concurrency": 3,
                "rps": 1000,  # 远高于服务能力，队列会积压
                "duration": 0.2,
                "warmup": 0.1,
                "drain_timeout": 0.05,  # 小于响应时间，强制触发收尾取消
            }
        },
    )
    evaluator_map = {probe.evaluator: registry.get(probe.evaluator)}
    t0 = asyncio.get_event_loop().time()
    results = await runner.run([probe], evaluator_map)
    elapsed = asyncio.get_event_loop().time() - t0
    assert len(results) == 1
    result = results[0]
    # 总耗时上限：warmup(0.1) + duration(0.2) + drain_timeout(0.05) + 少量开销 ≈ 0.5s
    assert elapsed < 1.0
    # 正式窗口为 0.2s，pressure_start/end 应反映正式窗口
    formal_duration_s = (result.pressure_end_ms - result.pressure_start_ms) / 1000.0
    assert abs(formal_duration_s - 0.2) < 0.05
    # 由于响应时间(0.5s) 超过 drain_timeout(0.05s)，正式窗口末启动的在途请求会被取消
    assert client.call_count > 0


@pytest.mark.asyncio
async def test_runner_pressure_warmup_queue_discarded():
    """正式阶段开始时，排队中尚未执行的预热请求应被丢弃，避免阻塞正式请求。"""
    client = FakeClientSlowStream(sleep_s=0.1)
    runner = Runner(client, RunConfig(concurrency=10))
    probe = Probe(
        id="pressure-warmup-discard",
        dimension="Network",
        repeat=1,
        evaluator="network_stream",
        request={"stream": True},
        extra={
            "pressure": {
                "concurrency": 2,
                "rps": 1000,  # 远高于服务能力，让预热队列积压
                "duration": 0.2,
                "warmup": 0.1,
                "drain_timeout": 0.3,
            }
        },
    )
    evaluator_map = {probe.evaluator: registry.get(probe.evaluator)}
    results = await runner.run([probe], evaluator_map)
    assert len(results) == 1
    result = results[0]
    warmup_runs = [r for r in result.runs if r.warmup]
    formal_runs = [r for r in result.runs if not r.warmup]
    # 在途预热最多 concurrency 个；大量排队预热应被丢弃，因此预热完成数不会接近注入数
    assert len(warmup_runs) <= 2
    # 正式请求应能执行
    assert len(formal_runs) > 0


@pytest.mark.asyncio
async def test_runner_inject_long_input_for_network_tps():
    """generate_input_tokens 会按目标 token 数生成长英文输入，支持调整估算比例。"""
    client = FakeClient()
    runner = Runner(client, RunConfig(concurrency=1))
    probe = Probe(
        id="network-tps-1k",
        dimension="Network",
        repeat=1,
        evaluator="network_stream",
        request={"messages": [{"role": "user", "content": ""}]},
        extra={"generate_input_tokens": 1000},
    )
    payload = runner._prepare_payload(probe)
    content = payload["messages"][0]["content"]
    # 默认按 6.5 字符/token 估算，1000 token 约 6500 字符
    assert len(content) >= 1000 * 6 - 100
    assert "Artificial intelligence" in content

    # 自定义比例
    probe.extra["input_chars_per_token"] = 6.7
    payload = runner._prepare_payload(probe)
    content = payload["messages"][0]["content"]
    assert len(content) >= 1000 * 6.7 - 100


@pytest.mark.asyncio
async def test_runner_two_step_tool_loop():
    """配置 tool_responses 后，runner 应自动完成多轮工具调用。"""
    client = FakeClientTwoStep()
    runner = Runner(client, RunConfig(concurrency=1))
    probes = [
        Probe(
            id="two-step-order",
            dimension="Capability",
            repeat=1,
            evaluator="tool_two_step_order",
            request={
                "messages": [{"role": "user", "content": "查询张三的订单状态。"}],
                "temperature": 0,
                "max_tokens": 1000,
            },
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "get_user_id",
                        "description": "Get user id by name",
                        "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "get_order_status",
                        "description": "Get order status by user id",
                        "parameters": {"type": "object", "properties": {"user_id": {"type": "string"}}, "required": ["user_id"]},
                    },
                },
            ],
            tool_responses={"get_user_id": '{"user_id": "user_123"}', "get_order_status": '{"status": "shipped"}'},
        )
    ]
    evaluator_map = {p.evaluator: registry.get(p.evaluator) for p in probes}
    results = await runner.run(probes, evaluator_map)
    assert len(results) == 1
    assert results[0].score == 1.0
    run = results[0].runs[0]
    tool_names = [tc.get("function", {}).get("name") for tc in run.tool_calls or []]
    assert tool_names == ["get_user_id", "get_order_status"]
