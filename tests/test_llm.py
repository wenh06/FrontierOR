"""Offline unit tests for agent.llm using httpx.MockTransport."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path
from typing import Any

import httpx
import pytest

from agent.llm import (
    FailoverLLMClient,
    LLMConfig,
    LLMHTTPError,
    LLMMessage,
    LLMTruncatedError,
    MockLLMClient,
    OpenAICompatibleClient,
    UsageTracker,
    build_role_client,
    load_provider_configs,
)


def _make_client(
    cfg: LLMConfig,
    handler,
    *,
    tracker: UsageTracker | None = None,
) -> OpenAICompatibleClient:
    transport = httpx.MockTransport(handler)
    http_client = httpx.Client(transport=transport)
    return OpenAICompatibleClient(cfg, http_client=http_client, tracker=tracker)


def test_responses_multiturn_uses_plain_string_content() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "id": "resp_123",
                "model": "deepseek-flash",
                "status": "completed",
                "output": [
                    {
                        "type": "reasoning",
                        "summary": [{"type": "summary_text", "text": "step by step"}],
                    },
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "OK2"}],
                    },
                ],
                "usage": {
                    "input_tokens": 25,
                    "output_tokens": 12,
                    "total_tokens": 37,
                    "input_tokens_details": {"cached_tokens": 10},
                    "output_tokens_details": {"reasoning_tokens": 8},
                },
            },
        )

    cfg = LLMConfig(
        name="deepseek_flash",
        provider="deepseek",
        api_key="test-key",
        reasoning_effort="high",
    )
    tracker = UsageTracker()
    client = _make_client(cfg, handler, tracker=tracker)

    resp = client.chat(
        [
            LLMMessage(role="system", content="Be concise."),
            LLMMessage(role="user", content="Say OK"),
            LLMMessage(role="assistant", content="OK"),
            LLMMessage(role="user", content="Say OK2"),
        ]
    )

    assert captured["url"] == "https://api.deepseek.com/responses"
    assert captured["body"]["instructions"] == "Be concise."
    assert captured["body"]["reasoning"] == {"effort": "high"}
    assert "max_output_tokens" not in captured["body"]
    assert captured["body"]["input"] == [
        {"role": "user", "content": "Say OK"},
        {"role": "assistant", "content": "OK"},
        {"role": "user", "content": "Say OK2"},
    ]
    assert resp.content == "OK2"
    assert resp.reasoning == "step by step"
    assert resp.wire_api == "responses"
    assert resp.usage.input_tokens == 25
    assert resp.usage.output_tokens == 12
    assert resp.usage.reasoning_tokens == 8
    assert resp.usage.cached_tokens == 10
    assert tracker.summary()["total_tokens"] == 37


def test_responses_incomplete_does_not_retry() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json={
                "id": "resp_inc",
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
                "output": [],
                "usage": {"output_tokens_details": {"reasoning_tokens": 4096}},
            },
        )

    cfg = LLMConfig(name="ds", provider="deepseek", api_key="k", max_attempts=3, retry_backoff_seconds=0.0)
    client = _make_client(cfg, handler)

    with pytest.raises(LLMTruncatedError, match=r"status=incomplete.*reasoning_tokens=4096") as exc_info:
        client.chat([LLMMessage(role="user", content="solve")])
    assert exc_info.value.reason == "max_output_tokens"
    assert exc_info.value.reasoning_tokens == 4096
    assert calls == 1


def test_chat_completions_reasoning_effort_and_length_no_retry() -> None:
    seen_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen_payloads.append(body)
        if len(seen_payloads) == 1:
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl_1",
                    "model": "gemini-helium",
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "reasoning_content": "thinking...",
                                "content": [{"type": "text", "text": "42"}],
                            },
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 5,
                        "prompt_cache_hit_tokens": 4,
                    },
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl_2",
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {"role": "assistant", "reasoning_content": "cut off", "content": ""},
                    }
                ],
            },
        )

    cfg = LLMConfig(
        name="gemini_helium",
        provider="gemini",
        api_key="k",
        reasoning_effort="medium",
        max_attempts=3,
        retry_backoff_seconds=0.0,
    )
    client = _make_client(cfg, handler)

    resp = client.chat([{"role": "user", "content": "answer"}])
    assert seen_payloads[0]["reasoning_effort"] == "medium"
    assert resp.content == "42"
    assert resp.reasoning == "thinking..."
    assert resp.usage.cached_tokens == 4

    with pytest.raises(LLMTruncatedError, match="finish_reason=length") as exc_info:
        client.chat([{"role": "user", "content": "long"}])
    assert exc_info.value.reason == "length"
    assert exc_info.value.partial_reasoning == "cut off"
    # Second request must NOT have been retried.
    assert len(seen_payloads) == 2


def test_http_429_retries_and_400_exposes_body() -> None:
    attempts = 0

    def handler_429(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "0"}, json={"error": {"message": "rate limited"}})
        return httpx.Response(
            200,
            json={
                "status": "completed",
                "output_text": "recovered",
            },
        )

    cfg = LLMConfig(name="ds", provider="deepseek", api_key="k", max_attempts=3, retry_backoff_seconds=0.0)
    resp = _make_client(cfg, handler_429).chat([LLMMessage(role="user", content="hi")])
    assert attempts == 2
    assert resp.attempts == 2
    assert resp.content == "recovered"

    def handler_400(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": {"message": "model_not_found: bad-slug"}})

    with pytest.raises(LLMHTTPError, match="model_not_found: bad-slug") as exc_info:
        _make_client(cfg, handler_400).chat([LLMMessage(role="user", content="hi")])
    assert exc_info.value.status_code == 400


def test_streaming_chat_and_responses() -> None:
    chat_sse = (
        'data: {"id":"c1","model":"gemini-helium","choices":[{"delta":{"reasoning_content":"r1"}}]}\n\n'
        'data: {"id":"c1","choices":[{"delta":{"content":"hel"}}]}\n\n'
        'data: {"id":"c1","choices":[{"delta":{"content":"lo"},"finish_reason":"stop"}]}\n\n'
        'data: {"id":"c1","choices":[],"usage":{"prompt_tokens":3,"completion_tokens":2}}\n\n'
        "data: [DONE]\n\n"
    )
    chat_cfg = LLMConfig(name="gem", provider="gemini", api_key="k", stream=True)
    chat_client = _make_client(chat_cfg, lambda req: httpx.Response(200, content=chat_sse.encode()))
    chat_resp = chat_client.chat([LLMMessage(role="user", content="hi")])
    assert chat_resp.content == "hello"
    assert chat_resp.reasoning == "r1"
    assert chat_resp.usage.total_tokens == 5

    resp_sse = (
        'data: {"type":"response.reasoning_summary_text.delta","delta":"think "}\n\n'
        'data: {"type":"response.output_text.delta","delta":"OK"}\n\n'
        'data: {"type":"response.completed","response":{"id":"r1","status":"completed",'
        '"output_text":"OK","usage":{"input_tokens":7,"output_tokens":3}}}\n\n'
    )
    resp_cfg = LLMConfig(name="ds", provider="deepseek", api_key="k", stream=True)
    resp_client = _make_client(resp_cfg, lambda req: httpx.Response(200, content=resp_sse.encode()))
    resp = resp_client.chat([LLMMessage(role="user", content="hi")])
    assert resp.content == "OK"
    assert resp.reasoning == "think "
    assert resp.usage.total_tokens == 10

    err_sse = 'data: {"type":"error","error":{"code":"rate_limit","message":"quota hit"}}\n\n'
    err_client = _make_client(resp_cfg, lambda req: httpx.Response(200, content=err_sse.encode()))
    with pytest.raises(RuntimeError, match="quota hit"):
        err_client.chat([LLMMessage(role="user", content="hi")])


def test_project_frontieror_toml_and_failover(monkeypatch: pytest.MonkeyPatch) -> None:
    toml_path = Path(__file__).resolve().parents[1] / "frontieror.toml"
    settings = tomllib.loads(toml_path.read_text(encoding="utf-8"))["agent"]

    monkeypatch.setenv("DEEPSEEK_API_KEY", "ds-key")
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    monkeypatch.delenv("QWEN_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "gem-key")

    configs = load_provider_configs(settings)
    assert set(configs) >= {"deepseek_flash", "deepseek_pro", "qwen_max", "gemini_helium"}
    assert configs["deepseek_flash"].wire_api == "responses"
    assert configs["deepseek_flash"].reasoning_effort == "max"
    assert configs["deepseek_flash"].max_tokens == 131072
    assert configs["deepseek_flash"].stream is True
    assert configs["deepseek_pro"].reasoning_effort == "max"
    assert configs["deepseek_pro"].max_tokens == 131072
    assert configs["qwen_max"].base_url == "https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
    assert configs["qwen_max"].model == "qwen4-max"
    assert configs["qwen_max"].reasoning_effort == "high"
    assert configs["qwen_max"].max_tokens == 65536
    assert configs["gemini_helium"].wire_api == "chat_completions"
    assert configs["gemini_helium"].model == "gemini-helium"
    assert configs["gemini_helium"].max_tokens == 32768

    role_client = build_role_client(settings, role="coder")
    assert isinstance(role_client, FailoverLLMClient)
    assert [name for name, _ in role_client.clients] == ["deepseek_flash", "gemini_helium"]
    assert role_client.skipped[0]["provider"] == "qwen_max"
    role_client.close()

    # Failover preserves trace when primary raises.
    class _Broken:
        def chat(self, *args: Any, **kwargs: Any):
            raise LLMHTTPError(503, "https://example.com", "overloaded")

    failover = FailoverLLMClient([("primary", _Broken()), ("backup", MockLLMClient(["backup-ok"]))])
    out = failover.chat([LLMMessage(role="user", content="ping")])
    assert out.content == "backup-ok"
    assert out.fallback_trace[0]["provider"] == "primary"
