from __future__ import annotations

import asyncio
import logging
import random
import string
import time
from collections import defaultdict
from typing import Any

import httpx

from llm_probe.client import OpenAIClient
from llm_probe.evaluators.registry import EvalResult
from llm_probe.models import Probe, ProbeResult, ProbeRun, RunConfig
from llm_probe.token_counter import usage_tokens

logger = logging.getLogger(__name__)


class _TokenBucket:
    """简易令牌桶，用于压力测试按目标 RPS 限速。"""

    def __init__(self, rate: float, capacity: float | None = None):
        self.rate = rate
        self.capacity = capacity if capacity is not None else rate
        self.tokens = self.capacity
        self.last_update = time.perf_counter()
        self._lock = asyncio.Lock()

    async def acquire(self, tokens: float = 1.0) -> None:
        async with self._lock:
            while True:
                now = time.perf_counter()
                elapsed = now - self.last_update
                self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)
                self.last_update = now
                if self.tokens >= tokens:
                    self.tokens -= tokens
                    return
                wait = (tokens - self.tokens) / self.rate
                await asyncio.sleep(wait)


class Runner:
    def __init__(self, client: OpenAIClient, run_cfg: RunConfig):
        self.client = client
        self.run_cfg = run_cfg
        self.semaphore = asyncio.Semaphore(run_cfg.concurrency)
        self._rate_lock = asyncio.Lock()
        self._last_request_time: float | None = None

    async def run(self, probes: list[Probe], evaluator_map: dict[str, Any]) -> list[ProbeResult]:
        tasks = [self._run_probe(p, evaluator_map[p.evaluator]) for p in probes]
        return await asyncio.gather(*tasks)

    async def _rate_limit(self):
        rps = self.run_cfg.requests_per_second
        if not rps:
            return
        async with self._rate_lock:
            now = time.perf_counter()
            if self._last_request_time is not None:
                wait = 1.0 / rps - (now - self._last_request_time)
                if wait > 0:
                    await asyncio.sleep(wait)
            self._last_request_time = time.perf_counter()

    async def _run_probe(self, probe: Probe, evaluate) -> ProbeResult:
        logger.info("-" * 80)
        logger.info(f"[PROBE START] id={probe.id} dimension={probe.dimension} evaluator={probe.evaluator} repeat={probe.repeat}")
        logger.info("-" * 80)
        is_pressure = probe.extra.get("pressure", False)
        pressure_start: float | None = None
        pressure_end: float | None = None

        async def _run_one(i: int) -> ProbeRun:
            await self._rate_limit()
            return await self._single_run(probe, i)

        if is_pressure:
            # 压力测试：按并发数、目标 RPS、总时长、预热时长执行
            runs, pressure_start, pressure_end = await self._run_pressure_probe(probe)
            wall_ms = (time.perf_counter() - pressure_start) * 1000
            logger.info(
                f"[PROBE PRESSURE] id={probe.id} formal_elapsed={(pressure_end - pressure_start) * 1000:.2f}ms "
                f"wall_elapsed={wall_ms:.2f}ms total_runs={len(runs)} "
                f"warmup_runs={sum(1 for r in runs if r.warmup)}"
            )
        else:
            runs = []
            for i in range(probe.repeat):
                run = await _run_one(i)
                runs.append(run)

        # 评分与网络指标排除预热请求；计费仍包含全部请求
        formal_runs = [r for r in runs if not r.warmup]
        eval_out = evaluate(formal_runs, probe)
        score = float(eval_out.score) if isinstance(eval_out, EvalResult) else float(eval_out)
        verdicts = eval_out.reasons if isinstance(eval_out, EvalResult) else []
        if len(verdicts) == len(formal_runs):
            for idx, reason in enumerate(verdicts):
                logger.info(f"[probe={probe.id} run={idx}] VERDICT -> score={score:.2f} reason={reason}")
        elif verdicts:
            logger.info(f"[probe={probe.id}] VERDICT -> score={score:.2f} reason={verdicts[0]}")

        tokens: dict[str, int] = defaultdict(int)
        for run in runs:
            u = run.usage or {}
            tokens["input"] += int(u.get("prompt_tokens", 0))
            tokens["output"] += int(u.get("completion_tokens", 0))
            tokens["cached"] += int(u.get("cached_tokens", 0) or u.get("prompt_cache_hit_tokens", 0) or 0)
            tokens["cache_creation"] += int(u.get("cache_creation_tokens", 0) or u.get("prompt_cache_miss_tokens", 0) or 0)

        latency = sum(r.latency_ms for r in runs) / len(runs) if runs else 0.0

        result = ProbeResult(
            probe_id=probe.id,
            dimension=probe.dimension,
            score=score,
            weight=probe.weight,
            runs=runs,
            verdicts=verdicts,
            tokens=dict(tokens),
            latency_ms=round(latency, 2),
            pressure_start_ms=round(pressure_start * 1000, 2) if pressure_start is not None else None,
            pressure_end_ms=round(pressure_end * 1000, 2) if pressure_end is not None else None,
        )
        logger.info(f"[PROBE END] id={probe.id} score={score:.2f} tokens={dict(tokens)} verdict_count={len(verdicts)}")
        return result

    async def _run_pressure_probe(self, probe: Probe) -> tuple[list[ProbeRun], float, float]:
        """按并发数、目标 RPS、总时长、预热时长执行压力测试。

        pressure 配置示例（放在 probe.extra 中）：
          pressure:
            concurrency: 5
            rps: 20
            duration: 120
            warmup: 30
            drain_timeout: 60    # 注入结束后允许在途请求收尾的最大秒数，默认 60
        """
        cfg = probe.extra.get("pressure", {})
        concurrency = cfg.get("concurrency", self.run_cfg.concurrency)
        target_rps = cfg.get("rps", 0)
        duration_s = cfg.get("duration", 60)
        warmup_s = cfg.get("warmup", 0)
        drain_timeout_s = cfg.get("drain_timeout", 60)

        queue: asyncio.Queue[bool] = asyncio.Queue()
        stop_event = asyncio.Event()
        discard_warmup = asyncio.Event()
        sem = asyncio.Semaphore(concurrency)
        bucket = _TokenBucket(target_rps, target_rps) if target_rps > 0 else None

        pressure_start = time.perf_counter()
        formal_start = pressure_start + warmup_s
        formal_end = formal_start + duration_s
        hard_deadline = formal_end + drain_timeout_s
        # 压力测试所有请求内容相同，预先准备 payload 避免 per-request 重复构造
        pressure_payload = self._prepare_payload(probe)

        async def producer() -> None:
            start = pressure_start
            # 预热阶段
            while time.perf_counter() - start < warmup_s:
                if bucket:
                    await bucket.acquire(1)
                queue.put_nowait(True)
            # 进入正式阶段前，丢弃还在队列里未开始执行的预热请求，避免它们阻塞正式请求
            discard_warmup.set()
            # 正式阶段
            while time.perf_counter() - start < warmup_s + duration_s:
                if bucket:
                    await bucket.acquire(1)
                queue.put_nowait(False)
            stop_event.set()

        async def worker() -> list[ProbeRun]:
            runs: list[ProbeRun] = []
            while time.perf_counter() < hard_deadline:
                now = time.perf_counter()
                # 正式窗口结束后不再从队列取新请求，但会把当前在途请求跑完
                if now >= formal_end:
                    break
                try:
                    is_warmup = await asyncio.wait_for(queue.get(), timeout=0.1)
                except asyncio.TimeoutError:
                    continue
                # 正式阶段已经启动，排队中尚未执行的预热请求直接丢弃
                if is_warmup and discard_warmup.is_set():
                    continue
                async with sem:
                    run = await self._execute_single_run(probe, 0, payload=pressure_payload)
                run.warmup = is_warmup
                runs.append(run)
            return runs

        producer_task = asyncio.create_task(producer())
        worker_tasks = [asyncio.create_task(worker()) for _ in range(concurrency)]
        await producer_task

        # 等 worker 自然退出；若超过 hard_deadline 还有在途请求则强制取消
        remaining = hard_deadline - time.perf_counter()
        if remaining > 0:
            await asyncio.wait(worker_tasks, timeout=remaining)
        for task in worker_tasks:
            if not task.done():
                task.cancel()
        gather_results = await asyncio.gather(*worker_tasks, return_exceptions=True)

        all_runs: list[ProbeRun] = []
        for item in gather_results:
            if isinstance(item, list):
                all_runs.extend(item)
            # 取消或异常的任务不贡献 run，避免虚假失败充斥结果

        return all_runs, formal_start, formal_end

    async def _single_run(self, probe: Probe, run_index: int) -> ProbeRun:
        """带全局并发控制的单次请求入口。"""
        async with self.semaphore:
            return await self._execute_single_run(probe, run_index)

    async def _execute_single_run(
        self, probe: Probe, run_index: int, payload: dict[str, Any] | None = None
    ) -> ProbeRun:
        """实际执行单次请求，供压力测试绕过全局 semaphore 直接调用。

        压力测试可传入预准备的 payload，避免每次重复构造。
        """
        if payload is None:
            payload = self._prepare_payload(probe)
        self._log_request(probe, run_index, payload)
        try:
            if payload.get("stream"):
                resp = await self.client.chat_stream(payload)
                run = ProbeRun(
                    run_index=run_index,
                    status="success",
                    latency_ms=round(resp["latency_ms"], 2),
                    ttft_ms=round(resp["ttft_ms"], 2) if resp.get("ttft_ms") is not None else None,
                    output=resp.get("content"),
                    tool_calls=resp.get("tool_calls"),
                    usage=resp.get("usage"),
                    finish_reason=resp.get("finish_reason"),
                    raw_request=payload,
                    raw_response=resp,
                    stream_events=len(resp.get("events", [])),
                )
                self._log_response(probe, run_index, run)
                return run
            else:
                run = await self._run_chat_loop(probe, run_index, payload)
                return run
        except Exception as exc:
            logger.warning(f"[probe={probe.id} run={run_index}] 请求失败: {exc}")
            error_detail = None
            if isinstance(exc, httpx.HTTPStatusError) and exc.response is not None:
                # 流式错误响应需先 aread 才能访问 .text
                await exc.response.aread()
                error_detail = exc.response.text[:1000]
                logger.warning(f"[probe={probe.id} run={run_index}] 响应体: {error_detail}")
            return ProbeRun(
                run_index=run_index,
                status="error",
                latency_ms=0.0,
                error=str(exc),
                error_detail=error_detail,
                raw_request=payload,
            )

    def _log_request(self, probe: Probe, run_index: int, payload: dict[str, Any]) -> None:
        summary = {
            "model": payload.get("model"),
            "stream": payload.get("stream", False),
            "max_tokens": payload.get("max_tokens"),
            "temperature": payload.get("temperature"),
            "top_p": payload.get("top_p"),
            "seed": payload.get("seed"),
            "tools_count": len(payload.get("tools", [])),
            "response_format": payload.get("response_format"),
        }
        # 取最后一条用户消息内容作为提示
        messages = payload.get("messages", [])
        last_user = next((m.get("content", "") for m in reversed(messages) if m.get("role") == "user"), "")
        content_preview = str(last_user)[:200].replace("\n", " ")
        logger.debug(f"[probe={probe.id} run={run_index}] REQUEST -> {summary} prompt_preview='{content_preview}...'")

    def _log_response(self, probe: Probe, run_index: int, run: ProbeRun) -> None:
        output_preview = (run.output or "")[:200].replace("\n", " ")
        tool_names = []
        if run.tool_calls:
            tool_names = [tc.get("function", {}).get("name") for tc in run.tool_calls]
        logger.debug(
            f"[probe={probe.id} run={run_index}] RESPONSE -> status={run.status} "
            f"latency={run.latency_ms}ms ttft={run.ttft_ms}ms "
            f"finish_reason={run.finish_reason} stream_events={run.stream_events} "
            f"usage={run.usage} tools={tool_names} output_preview='{output_preview}...'"
        )

    async def _run_chat_loop(self, probe: Probe, run_index: int, payload: dict[str, Any]) -> ProbeRun:
        """非流式请求的工具调用循环。

        当 probe 配置了 tool_responses 且模型返回 tool_calls 时，自动将 mock 工具结果
        追加到对话中并继续请求，直到模型给出最终回答或达到最大步数。
        """
        messages: list[dict[str, Any]] = list(payload.get("messages", []))
        loop_payload = {**payload, "messages": messages}
        all_tool_calls: list[dict[str, Any]] = []
        total_latency_ms = 0.0
        ttft_ms: float | None = None
        usage: dict[str, Any] | None = None
        finish_reason: str | None = None
        final_msg: dict[str, Any] = {}
        last_data: dict[str, Any] = {}
        max_steps = 5

        for step in range(max_steps):
            resp = await self.client.chat(loop_payload)
            data = resp.get("data", {})
            last_data = data
            choice = data.get("choices", [{}])[0]
            msg = choice.get("message", {})
            total_latency_ms += resp.get("latency_ms", 0.0)
            if ttft_ms is None and resp.get("ttft_ms") is not None:
                ttft_ms = resp["ttft_ms"]
            if data.get("usage"):
                usage = data["usage"]
            finish_reason = choice.get("finish_reason")
            tool_calls = msg.get("tool_calls")

            if tool_calls and probe.tool_responses:
                all_tool_calls.extend(tool_calls)
                # 将 assistant 的 tool_calls 消息加入历史
                messages.append(
                    {
                        "role": "assistant",
                        "content": msg.get("content") or "",
                        "tool_calls": tool_calls,
                    }
                )
                # 根据 tool_responses 配置构造 tool 结果消息
                for tc in tool_calls:
                    name = tc.get("function", {}).get("name")
                    tc_id = tc.get("id", "")
                    mock = (probe.tool_responses or {}).get(name, "")
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc_id,
                            "content": str(mock),
                        }
                    )
                loop_payload["messages"] = messages
                self._log_request(probe, run_index, loop_payload)
                continue

            final_msg = msg
            break

        output = (
            final_msg.get("content")
            or final_msg.get("reasoning_content")
            or final_msg.get("reasoning")
            or ""
        )
        run = ProbeRun(
            run_index=run_index,
            status="success",
            latency_ms=round(total_latency_ms, 2),
            ttft_ms=round(ttft_ms, 2) if ttft_ms is not None else None,
            output=output,
            tool_calls=all_tool_calls or final_msg.get("tool_calls"),
            usage=usage,
            finish_reason=finish_reason,
            raw_request=loop_payload,
            raw_response=last_data,
        )
        self._log_response(probe, run_index, run)
        return run

    def _prepare_payload(self, probe: Probe) -> dict[str, Any]:
        payload = probe.request.copy()
        payload["model"] = self.client.cfg.model
        if self.run_cfg.seed is not None and "seed" not in payload:
            payload.setdefault("seed", self.run_cfg.seed)
        if probe.tools is not None:
            payload["tools"] = probe.tools
        if probe.response_format is not None:
            payload["response_format"] = probe.response_format
        # 长上下文探测动态生成文本
        if probe.extra.get("generate_context"):
            payload = self._inject_long_context(payload, probe)
        # 网络 TPS 压测：按目标 token 数生成长输入
        if probe.extra.get("generate_input_tokens"):
            payload = self._inject_long_input(payload, probe)
        return payload

    _LONG_INPUT_BASE = (
        "Artificial intelligence is transforming the way humans interact with machines. "
        "Large language models process vast amounts of text to generate coherent and contextually relevant responses. "
    )

    def _inject_long_input(self, payload: dict[str, Any], probe: Probe) -> dict[str, Any]:
        """按目标输入 token 数生成确定性英文文本，用于网络输入吞吐压测。

        支持在 probe.extra 中通过 input_chars_per_token 调整估算比例（默认 6.5），
        以适配不同模型的 tokenizer。例如你反馈 30k 目标实际返回约 17876 token，
        比例约为 6.7，可在 probe 中配置 input_chars_per_token: 6.7。
        """
        target_tokens = int(probe.extra.get("generate_input_tokens", 1000))
        chars_per_token = float(probe.extra.get("input_chars_per_token", 6.5))
        base_len = len(self._LONG_INPUT_BASE)
        needed_chars = int(target_tokens * chars_per_token)
        repeats = (needed_chars + base_len - 1) // base_len
        content = (self._LONG_INPUT_BASE * repeats)[:needed_chars]
        messages = list(payload.get("messages", []))
        if messages and messages[-1].get("role") == "user":
            messages[-1]["content"] = content
        else:
            messages.append({"role": "user", "content": content})
        payload["messages"] = messages
        logger.debug(
            f"[inject_long_input] target_tokens={target_tokens} chars_per_token={chars_per_token} "
            f"generated_chars={len(content)}"
        )
        return payload

    def _inject_long_context(self, payload: dict[str, Any], probe: Probe) -> dict[str, Any]:
        needle = probe.extra.get("needle", "特别标记的针")
        approx_tokens = probe.extra.get("approx_tokens", 2000)
        seed = self.run_cfg.seed or 42
        rng = random.Random(f"{seed}-{probe.id}")
        # 生成随机英文填充文本，约 4 字符/token
        needed_chars = approx_tokens * 4
        filler = "".join(rng.choices(string.ascii_letters + string.digits + " ", k=needed_chars))
        insert_at = rng.randint(0, len(filler))
        context = filler[:insert_at] + needle + filler[insert_at:]
        prompt = probe.extra.get("prompt_template", "请复述下面文本中隐藏的关键句。\n\n{context}\n\n关键句是：")
        user_content = prompt.format(context=context)
        # 替换 messages 中最后一条 user 消息
        messages = payload.get("messages", [])
        if messages and messages[-1].get("role") == "user":
            messages[-1]["content"] = user_content
        else:
            messages.append({"role": "user", "content": user_content})
        payload["messages"] = messages
        return payload
