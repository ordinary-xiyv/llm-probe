import json

import httpx
import pytest
import respx

from llm_probe.client import OpenAIClient
from llm_probe.models import EndpointConfig


@pytest.fixture
def cfg():
    return EndpointConfig(base_url="https://example.com/v1", api_key="test-key", model="m")


@respx.mock
async def test_chat_non_stream(cfg):
    route = respx.post("https://example.com/v1/chat/completions").mock(return_value=httpx.Response(200, json={
        "id": "1", "object": "chat.completion", "created": 1, "model": "m",
        "choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
    }))
    async with OpenAIClient(cfg) as client:
        resp = await client.chat({"messages": [{"role": "user", "content": "hi"}]})
    assert resp["data"]["choices"][0]["message"]["content"] == "hello"
    assert route.called


@respx.mock
async def test_chat_stream(cfg):
    chunks = [
        {"choices": [{"delta": {"role": "assistant"}, "finish_reason": None}]},
        {"choices": [{"delta": {"content": "hi"}, "finish_reason": None}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}},
    ]
    body = "\n".join(f"data: {json.dumps(c)}" for c in chunks) + "\ndata: [DONE]\n"
    route = respx.post("https://example.com/v1/chat/completions").mock(return_value=httpx.Response(200, text=body))
    async with OpenAIClient(cfg) as client:
        resp = await client.chat_stream({"messages": [{"role": "user", "content": "hi"}]})
    assert resp["content"] == "hi"
    assert resp["finish_reason"] == "stop"
    assert len(resp["events"]) == 4
    assert resp["usage"] == {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}
    # 校验请求携带了 stream_options.include_usage
    sent = json.loads(route.calls.last.request.content)
    assert sent["stream_options"]["include_usage"] is True
    assert route.called


@respx.mock
async def test_chat_stream_reasoning_content_fallback(cfg):
    """流式返回只有 reasoning_content 没有 content 时，应取 reasoning_content 作为输出。"""
    chunks = [
        {"choices": [{"delta": {"role": "assistant"}, "finish_reason": None}]},
        {"choices": [{"delta": {"reasoning_content": "thinking..."}, "finish_reason": None}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}},
    ]
    body = "\n".join(f"data: {json.dumps(c)}" for c in chunks) + "\ndata: [DONE]\n"
    respx.post("https://example.com/v1/chat/completions").mock(return_value=httpx.Response(200, text=body))
    async with OpenAIClient(cfg) as client:
        resp = await client.chat_stream({"messages": [{"role": "user", "content": "hi"}]})
    assert resp["content"] == "thinking..."
    assert resp["finish_reason"] == "stop"


@respx.mock
async def test_chat_stream_reasoning_fallback(cfg):
    """流式返回只有 reasoning 字段没有 content 时，应取 reasoning 作为输出。"""
    chunks = [
        {"choices": [{"delta": {"role": "assistant"}, "finish_reason": None}]},
        {"choices": [{"delta": {"reasoning": "thinking..."}, "finish_reason": None}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}},
    ]
    body = "\n".join(f"data: {json.dumps(c)}" for c in chunks) + "\ndata: [DONE]\n"
    respx.post("https://example.com/v1/chat/completions").mock(return_value=httpx.Response(200, text=body))
    async with OpenAIClient(cfg) as client:
        resp = await client.chat_stream({"messages": [{"role": "user", "content": "hi"}]})
    assert resp["content"] == "thinking..."
    assert resp["finish_reason"] == "stop"


@respx.mock
async def test_chat_non_stream_reasoning_fallback(cfg):
    """非流式返回 reasoning 字段没有 content 时，应取 reasoning 作为输出。"""
    respx.post("https://example.com/v1/chat/completions").mock(return_value=httpx.Response(200, json={
        "id": "1", "object": "chat.completion", "created": 1, "model": "m",
        "choices": [{"message": {"reasoning": "thinking..."}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
    }))
    async with OpenAIClient(cfg) as client:
        resp = await client.chat({"messages": [{"role": "user", "content": "hi"}]})
    assert resp["data"]["choices"][0]["message"]["reasoning"] == "thinking..."


@respx.mock
async def test_chat_stream_http_error_reads_body(cfg):
    """流式请求返回 HTTP 错误时，应能正确读取错误响应体而不是抛 ResponseNotRead。"""
    respx.post("https://example.com/v1/chat/completions").mock(
        return_value=httpx.Response(400, text="invalid request")
    )
    async with OpenAIClient(cfg) as client:
        with pytest.raises(httpx.HTTPStatusError) as exc_info:
            await client.chat_stream({"messages": [{"role": "user", "content": "hi"}]})
    assert exc_info.value.response.status_code == 400
