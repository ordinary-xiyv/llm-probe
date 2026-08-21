from __future__ import annotations

import json
import logging
import time
from typing import Any

import httpx

from llm_probe.models import EndpointConfig

logger = logging.getLogger(__name__)


class OpenAIClient:
    def __init__(self, cfg: EndpointConfig):
        self.cfg = cfg
        self.client = httpx.AsyncClient(
            base_url=cfg.base_url.rstrip("/"),
            headers={
                "Authorization": f"Bearer {cfg.api_key}",
                "Content-Type": "application/json",
            },
            timeout=cfg.timeout,
            trust_env=False,
        )

    async def chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        logger.debug(f"HTTP POST {self.cfg.base_url}/chat/completions stream=False")
        t0 = time.perf_counter()
        try:
            response = await self.client.post("/chat/completions", json=payload)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            body = exc.response.text[:800]
            logger.warning(f"HTTP error {exc.response.status_code} response body: {body}")
            raise
        latency = (time.perf_counter() - t0) * 1000
        data = response.json()
        return {
            "data": data,
            "latency_ms": latency,
            "ttft_ms": latency,
            "events": [],
        }

    async def chat_stream(self, payload: dict[str, Any]) -> dict[str, Any]:
        payload = {**payload, "stream": True}
        # 请求服务端在流式最后一个 chunk 返回 usage
        payload.setdefault("stream_options", {})
        payload["stream_options"]["include_usage"] = True
        logger.debug(f"HTTP POST {self.cfg.base_url}/chat/completions stream=True")
        t0 = time.perf_counter()
        ttft: float | None = None
        events: list[str] = []
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        usage: dict[str, Any] | None = None
        finish_reason: str | None = None
        tool_calls_parts: dict[int, dict[str, Any]] = {}

        stream_cm = self.client.stream("POST", "/chat/completions", json=payload)
        r = None
        try:
            async with stream_cm as r:
                try:
                    r.raise_for_status()
                except httpx.HTTPStatusError as exc:
                    # 流式响应未消费时不能直接访问 .text，需先 aread
                    await exc.response.aread()
                    body = exc.response.text[:800]
                    logger.warning(f"HTTP error {exc.response.status_code} response body: {body}")
                    raise
                async for line in r.aiter_lines():
                    if not line.strip():
                        continue
                    if not line.startswith("data: "):
                        continue
                    chunk = line[6:].strip()
                    if chunk == "[DONE]":
                        break
                    if ttft is None:
                        ttft = (time.perf_counter() - t0) * 1000
                    events.append(chunk)
                    try:
                        obj = json.loads(chunk)
                    except json.JSONDecodeError:
                        continue
                    # usage 通常出现在 choices 为空的最终 chunk，优先捕获
                    if obj.get("usage"):
                        usage = obj["usage"]
                    choices = obj.get("choices") or []
                    if not choices:
                        continue
                    choice = choices[0]
                    delta = choice.get("delta", {})
                    if delta.get("content"):
                        content_parts.append(delta["content"])
                    if delta.get("reasoning_content"):
                        reasoning_parts.append(delta["reasoning_content"])
                    if delta.get("reasoning"):
                        reasoning_parts.append(delta["reasoning"])
                    # 流式 tool_calls 增量
                    for tc in delta.get("tool_calls") or []:
                        idx = tc.get("index", 0)
                        if idx not in tool_calls_parts:
                            tool_calls_parts[idx] = tc
                        else:
                            existing = tool_calls_parts[idx]
                            if "function" in tc and "function" in existing:
                                existing["function"]["arguments"] = existing["function"].get("arguments", "") + tc["function"].get("arguments", "")
                            existing.update({k: v for k, v in tc.items() if k != "function"})
                    if choice.get("finish_reason"):
                        finish_reason = choice["finish_reason"]
        finally:
            # 提前 break 时 httpx 会警告未消费响应体，显式关闭避免并发下残留连接
            if r is not None:
                await r.aclose()

        tool_calls = list(tool_calls_parts.values()) if tool_calls_parts else None
        full_content = "".join(content_parts)
        full_reasoning = "".join(reasoning_parts)
        # 优先取 content；没有 content 时取 reasoning_content / reasoning
        output = full_content or full_reasoning
        return {
            "content": output,
            "events": events,
            "finish_reason": finish_reason,
            "usage": usage,
            "tool_calls": tool_calls,
            "latency_ms": (time.perf_counter() - t0) * 1000,
            "ttft_ms": ttft,
        }

    async def close(self):
        await self.client.aclose()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        await self.close()
