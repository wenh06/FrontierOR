"""Multi-provider LLM client supporting Responses and Chat Completions APIs.

Configuration lives in ``frontieror.toml`` under ``[agent.providers.*]`` and ``[agent.roles]``,
while API keys are loaded from environment variables / ``.env``.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
import time
from email.utils import parsedate_to_datetime
from typing import Any, Literal, Protocol

import httpx
from pydantic import AliasChoices, BaseModel, Field

WireAPI = Literal["chat_completions", "responses"]

PROVIDER_PRESETS: dict[str, dict[str, Any]] = {
    "deepseek": {
        "base_url": "https://api.deepseek.com",
        "model": "deepseek-flash",
        "wire_api": "responses",
        "api_key_envs": ("DEEPSEEK_API_KEY",),
    },
    "qwen": {
        "base_url": "https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
        "model": "qwen4-max",
        "wire_api": "responses",
        "api_key_envs": ("DASHSCOPE_API_KEY", "QWEN_API_KEY"),
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "model": "gemini-helium",
        "wire_api": "chat_completions",
        "api_key_envs": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "model": "openai/gpt-5-nano",
        "wire_api": "chat_completions",
        "api_key_envs": ("OPENROUTER_API_KEY",),
    },
    "glm": {
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "model": "glm-5",
        "wire_api": "chat_completions",
        "api_key_envs": ("ZHIPUAI_API_KEY", "GLM_API_KEY"),
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-5-mini",
        "wire_api": "responses",
        "api_key_envs": ("OPENAI_API_KEY",),
    },
}


class LLMHTTPError(RuntimeError):
    """HTTP error carrying status code, response body excerpt, and optional Retry-After."""

    def __init__(
        self,
        status_code: int,
        url: str,
        body_preview: str,
        *,
        retry_after: float | None = None,
    ) -> None:
        self.status_code = status_code
        self.url = url
        self.body_preview = body_preview
        self.retry_after = retry_after
        detail = f": {body_preview}" if body_preview else ""
        super().__init__(f"HTTP {status_code} from {url}{detail}")


class LLMTruncatedError(RuntimeError):
    """Raised when output stopped due to token budget exhaustion before final text."""

    def __init__(
        self,
        message: str,
        *,
        reason: str | None = None,
        reasoning_tokens: int = 0,
        partial_reasoning: str = "",
    ) -> None:
        self.reason = reason
        self.reasoning_tokens = reasoning_tokens
        self.partial_reasoning = partial_reasoning
        super().__init__(message)


class LLMMessage(BaseModel):
    """One chat message with role, text content, and optional tool metadata."""

    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: str
    tool_call_id: str | None = None
    name: str | None = None


class LLMToolCall(BaseModel):
    """One provider-native tool/function call requested by the model."""

    call_id: str | None = None
    name: str
    arguments: dict[str, Any] | str | None = None
    raw: dict[str, Any] = Field(default_factory=dict)


class LLMUsage(BaseModel):
    """Normalized token accounting across Chat Completions and Responses APIs."""

    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cached_tokens: int = 0
    total_tokens: int = 0
    raw: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_raw(cls, raw: dict[str, Any] | None) -> LLMUsage:
        if not isinstance(raw, dict):
            return cls()

        input_tokens = _as_int(raw.get("input_tokens"))
        if input_tokens == 0:
            input_tokens = _as_int(raw.get("prompt_tokens"))

        output_tokens = _as_int(raw.get("output_tokens"))
        if output_tokens == 0:
            output_tokens = _as_int(raw.get("completion_tokens"))

        reasoning_tokens = 0
        for key in ("output_tokens_details", "completion_tokens_details"):
            details = raw.get(key)
            if isinstance(details, dict) and details.get("reasoning_tokens") is not None:
                reasoning_tokens = _as_int(details.get("reasoning_tokens"))
                break

        cached_tokens = 0
        for key in ("input_tokens_details", "prompt_tokens_details"):
            details = raw.get(key)
            if isinstance(details, dict) and details.get("cached_tokens") is not None:
                cached_tokens = _as_int(details.get("cached_tokens"))
                break
        if cached_tokens == 0 and raw.get("prompt_cache_hit_tokens") is not None:
            cached_tokens = _as_int(raw.get("prompt_cache_hit_tokens"))

        total_tokens = _as_int(raw.get("total_tokens"))
        if total_tokens == 0 and (input_tokens or output_tokens):
            total_tokens = input_tokens + output_tokens

        return cls(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            reasoning_tokens=reasoning_tokens,
            cached_tokens=cached_tokens,
            total_tokens=total_tokens,
            raw=raw,
        )


class UsageTracker:
    """Thread-safe accumulator for token usage and call counts across LLM calls."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.reasoning_tokens = 0
        self.cached_tokens = 0
        self.total_tokens = 0
        self.by_provider: dict[str, dict[str, int]] = {}

    def record(self, response: LLMResponse) -> None:
        usage = response.usage
        key = response.provider or "unknown"
        with self._lock:
            self.calls += 1
            self.input_tokens += usage.input_tokens
            self.output_tokens += usage.output_tokens
            self.reasoning_tokens += usage.reasoning_tokens
            self.cached_tokens += usage.cached_tokens
            self.total_tokens += usage.total_tokens

            bucket = self.by_provider.setdefault(
                key,
                {"calls": 0, "input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0, "total_tokens": 0},
            )
            bucket["calls"] += 1
            bucket["input_tokens"] += usage.input_tokens
            bucket["output_tokens"] += usage.output_tokens
            bucket["reasoning_tokens"] += usage.reasoning_tokens
            bucket["total_tokens"] += usage.total_tokens

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "calls": self.calls,
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "reasoning_tokens": self.reasoning_tokens,
                "cached_tokens": self.cached_tokens,
                "total_tokens": self.total_tokens,
                "by_provider": {k: dict(v) for k, v in self.by_provider.items()},
            }


class LLMResponse(BaseModel):
    """Normalized model response with text, reasoning, tool calls, usage, and trace."""

    content: str = ""
    reasoning: str = ""
    model: str | None = None
    provider: str | None = None
    wire_api: WireAPI | None = None
    usage: LLMUsage = Field(default_factory=LLMUsage)
    tool_calls: list[LLMToolCall] = Field(default_factory=list)
    finish_reason: str | None = None
    response_id: str | None = None
    attempts: int = 1
    latency_s: float = 0.0
    fallback_trace: list[dict[str, Any]] = Field(default_factory=list)
    raw: dict[str, Any] = Field(default_factory=dict)


class LLMConfig(BaseModel):
    """Configuration for one OpenAI-compatible provider deployment."""

    name: str = ""
    provider: str = "openai_compatible"
    base_url: str | None = None
    model: str | None = None
    wire_api: WireAPI | None = None
    api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("api_key", "experimental_bearer_token"),
    )
    api_key_env: str | None = None
    chat_completions_path: str = "/chat/completions"
    responses_path: str = "/responses"
    models_path: str = "/models"
    stream: bool = False
    timeout: float = 300.0
    connect_timeout: float = 15.0
    max_attempts: int = 3
    retry_backoff_seconds: float = 1.0
    max_backoff_seconds: float = 30.0
    temperature: float | None = None
    max_tokens: int | None = Field(
        default=None,
        validation_alias=AliasChoices("max_tokens", "max_output_tokens"),
    )
    reasoning_effort: str | None = Field(
        default=None,
        validation_alias=AliasChoices("reasoning_effort", "model_reasoning_effort"),
    )
    extra_headers: dict[str, str] = Field(default_factory=dict)
    extra_body: dict[str, Any] = Field(default_factory=dict)

    def model_post_init(self, __context: Any) -> None:
        preset = PROVIDER_PRESETS.get(self.provider.strip().lower(), {})

        if not self.name:
            self.name = self.provider
        if not self.base_url:
            self.base_url = preset.get("base_url")
        if not self.model:
            self.model = preset.get("model")
        if self.wire_api is None:
            self.wire_api = preset.get("wire_api", "chat_completions")

        if not self.api_key:
            self.api_key = self._resolve_api_key(preset)

        if not self.base_url or not self.model:
            raise ValueError(f"LLM config '{self.name}' requires both base_url and model")

    def _resolve_api_key(self, preset: dict[str, Any]) -> str | None:
        env_candidates: list[str] = []
        if self.api_key_env:
            env_candidates.append(self.api_key_env)
        env_candidates.extend(preset.get("api_key_envs", ()))
        for env_name in env_candidates:
            value = os.environ.get(env_name, "").strip()
            if value:
                return value
        return None

    @property
    def has_api_key(self) -> bool:
        return bool(self.api_key)

    @property
    def expected_key_hint(self) -> str:
        if self.api_key_env:
            return self.api_key_env
        preset = PROVIDER_PRESETS.get(self.provider.strip().lower(), {})
        envs = preset.get("api_key_envs", ())
        return envs[0] if envs else "API key"


class LLMClient(Protocol):
    """Provider-independent chat client."""

    def chat(
        self,
        messages: list[LLMMessage] | list[dict[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        stream: bool | None = None,
    ) -> LLMResponse:
        """Generate one assistant response."""


class OpenAICompatibleClient:
    """Reusable HTTP client supporting Responses API and Chat Completions API."""

    def __init__(
        self,
        config: LLMConfig,
        *,
        http_client: httpx.Client | None = None,
        tracker: UsageTracker | None = None,
    ) -> None:
        self.config = config
        self.tracker = tracker
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(
            timeout=httpx.Timeout(
                connect=config.connect_timeout,
                read=config.timeout,
                write=30.0,
                pool=30.0,
            ),
            follow_redirects=True,
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> OpenAICompatibleClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _endpoint(self, path: str) -> str:
        assert self.config.base_url is not None
        return self.config.base_url.rstrip("/") + "/" + path.lstrip("/")

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        headers.update(self.config.extra_headers)
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        return headers

    def _raise_for_status(self, response: httpx.Response) -> None:
        if response.status_code < 400:
            return
        try:
            body_text = response.text.strip()
        except Exception:
            body_text = ""
        raise LLMHTTPError(
            status_code=response.status_code,
            url=str(response.request.url),
            body_preview=body_text[:500],
            retry_after=_parse_retry_after(response.headers.get("Retry-After")),
        )

    def _post_json(self, payload: dict[str, Any], path: str) -> dict[str, Any]:
        url = self._endpoint(path)
        response = self._client.post(url, json=payload, headers=self._headers())
        self._raise_for_status(response)
        try:
            data = response.json()
        except json.JSONDecodeError as error:
            preview = response.text.strip()[:300]
            raise ValueError(f"Invalid JSON from {url}: {preview}") from error
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object from {url}, got {type(data).__name__}")
        return data

    def list_models(self) -> list[str]:
        """Query the provider's /models endpoint and return sorted model IDs."""
        url = self._endpoint(self.config.models_path)
        response = self._client.get(url, headers=self._headers())
        self._raise_for_status(response)
        data = response.json()
        items = data.get("data", []) if isinstance(data, dict) else []
        return sorted(str(item["id"]) for item in items if isinstance(item, dict) and item.get("id"))

    # ------------------------------------------------------------------
    # Chat Completions API
    # ------------------------------------------------------------------

    def _build_chat_payload(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float | None,
        max_tokens: int | None,
        reasoning_effort: str | None,
        tools: list[dict[str, Any]] | None,
        tool_choice: str | dict[str, Any] | None,
        use_stream: bool,
    ) -> dict[str, Any]:
        serialized_messages: list[dict[str, Any]] = []
        for msg in messages:
            item: dict[str, Any] = {"role": msg.role, "content": msg.content}
            if msg.tool_call_id:
                item["tool_call_id"] = msg.tool_call_id
            if msg.name:
                item["name"] = msg.name
            serialized_messages.append(item)

        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": serialized_messages,
            "stream": use_stream,
        }
        resolved_max_tokens = self.config.max_tokens if max_tokens is None else max_tokens
        if resolved_max_tokens is not None:
            payload["max_tokens"] = resolved_max_tokens
        if use_stream:
            payload["stream_options"] = {"include_usage": True}

        resolved_temp = self.config.temperature if temperature is None else temperature
        if resolved_temp is not None:
            payload["temperature"] = resolved_temp

        resolved_effort = self.config.reasoning_effort if reasoning_effort is None else reasoning_effort
        if resolved_effort:
            payload["reasoning_effort"] = resolved_effort

        if tools:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice

        payload.update(self.config.extra_body)
        return payload

    def _chat_completions(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float | None,
        max_tokens: int | None,
        reasoning_effort: str | None,
        tools: list[dict[str, Any]] | None,
        tool_choice: str | dict[str, Any] | None,
        use_stream: bool,
    ) -> LLMResponse:
        payload = self._build_chat_payload(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            tools=tools,
            tool_choice=tool_choice,
            use_stream=use_stream,
        )
        if use_stream:
            return self._chat_completions_stream(payload)

        raw = self._post_json(payload, self.config.chat_completions_path)
        return self._parse_chat_payload(raw)

    def _parse_chat_payload(self, raw: dict[str, Any]) -> LLMResponse:
        try:
            choice = raw["choices"][0]
            message = choice["message"]
        except (KeyError, IndexError, TypeError) as error:
            raise ValueError("LLM response does not contain choices[0].message") from error

        content = _extract_text_content(message.get("content"))
        reasoning = _extract_text_content(message.get("reasoning_content") or message.get("reasoning"))
        finish_reason = choice.get("finish_reason")
        tool_calls = _parse_chat_tool_calls(message.get("tool_calls"))

        if not content and not tool_calls:
            if finish_reason == "length":
                usage = LLMUsage.from_raw(raw.get("usage"))
                raise LLMTruncatedError(
                    "Chat completions output truncated (finish_reason=length) before final text; increase max_tokens",
                    reason="length",
                    reasoning_tokens=usage.reasoning_tokens,
                    partial_reasoning=reasoning,
                )
            if reasoning:
                raise ValueError(
                    f"Chat completions produced reasoning text without final content (finish_reason={finish_reason})"
                )
            raise ValueError("LLM returned neither text nor tool calls")

        return LLMResponse(
            content=content,
            reasoning=reasoning,
            model=raw.get("model") or self.config.model,
            provider=self.config.name,
            wire_api="chat_completions",
            usage=LLMUsage.from_raw(raw.get("usage")),
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            response_id=raw.get("id"),
            raw=raw,
        )

    def _chat_completions_stream(self, payload: dict[str, Any]) -> LLMResponse:
        url = self._endpoint(self.config.chat_completions_path)
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_call_acc: dict[int, dict[str, Any]] = {}
        finish_reason: str | None = None
        model_name: str | None = None
        response_id: str | None = None
        raw_usage: dict[str, Any] | None = None

        with self._client.stream("POST", url, json=payload, headers=self._headers()) as response:
            if response.status_code >= 400:
                response.read()
                self._raise_for_status(response)
            for event in _iter_sse_json(response):
                if isinstance(event.get("error"), dict):
                    raise RuntimeError(f"Chat completions stream error from {url}: {event['error']}")
                if not model_name and event.get("model"):
                    model_name = str(event["model"])
                if not response_id and event.get("id"):
                    response_id = str(event["id"])
                if isinstance(event.get("usage"), dict):
                    raw_usage = event["usage"]
                choices = event.get("choices")
                if not isinstance(choices, list) or not choices:
                    continue
                choice = choices[0]
                if not isinstance(choice, dict):
                    continue
                if choice.get("finish_reason"):
                    finish_reason = str(choice["finish_reason"])
                delta = choice.get("delta") or {}
                if not isinstance(delta, dict):
                    continue
                if delta.get("content"):
                    content_parts.append(_extract_text_content(delta["content"]))
                if delta.get("reasoning_content") or delta.get("reasoning"):
                    reasoning_parts.append(_extract_text_content(delta.get("reasoning_content") or delta.get("reasoning")))
                for tc in delta.get("tool_calls") or []:
                    if not isinstance(tc, dict):
                        continue
                    idx = _as_int(tc.get("index"))
                    entry = tool_call_acc.setdefault(idx, {"id": None, "name": "", "arguments": ""})
                    if tc.get("id"):
                        entry["id"] = str(tc["id"])
                    fn = tc.get("function") or {}
                    if isinstance(fn, dict):
                        if fn.get("name"):
                            entry["name"] += str(fn["name"])
                        if fn.get("arguments"):
                            entry["arguments"] += str(fn["arguments"])

        content = "".join(content_parts)
        reasoning = "".join(reasoning_parts)
        tool_calls = [
            LLMToolCall(
                call_id=entry["id"],
                name=entry["name"],
                arguments=_parse_tool_arguments(entry["arguments"]),
                raw=entry,
            )
            for _, entry in sorted(tool_call_acc.items())
            if entry["name"]
        ]

        if not content and not tool_calls:
            if finish_reason == "length":
                usage = LLMUsage.from_raw(raw_usage)
                raise LLMTruncatedError(
                    "Chat completions stream truncated (finish_reason=length) before final text; increase max_tokens",
                    reason="length",
                    reasoning_tokens=usage.reasoning_tokens,
                    partial_reasoning=reasoning,
                )
            raise ValueError("LLM stream returned neither text nor tool calls")

        return LLMResponse(
            content=content,
            reasoning=reasoning,
            model=model_name or self.config.model,
            provider=self.config.name,
            wire_api="chat_completions",
            usage=LLMUsage.from_raw(raw_usage),
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            response_id=response_id,
            raw={"streamed": True, "usage": raw_usage or {}},
        )

    # ------------------------------------------------------------------
    # Responses API
    # ------------------------------------------------------------------

    def _build_responses_payload(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float | None,
        max_tokens: int | None,
        reasoning_effort: str | None,
        tools: list[dict[str, Any]] | None,
        tool_choice: str | dict[str, Any] | None,
        use_stream: bool,
    ) -> dict[str, Any]:
        instructions = "\n\n".join(msg.content for msg in messages if msg.role in {"system", "developer"})
        input_items: list[dict[str, Any]] = []
        for msg in messages:
            if msg.role in {"system", "developer"}:
                continue
            if msg.role == "tool":
                input_items.append(
                    {
                        "type": "function_call_output",
                        "call_id": msg.tool_call_id or "",
                        "output": msg.content,
                    }
                )
            else:
                # Pass plain string content (OpenAI Responses API Conversation State standard),
                # avoiding both `input_text` rejection on assistant turns and `output_text` rejection
                # on strict OpenAI-compatible gateways.
                input_items.append({"role": msg.role, "content": msg.content})

        payload: dict[str, Any] = {
            "model": self.config.model,
            "input": input_items,
        }
        resolved_max_tokens = self.config.max_tokens if max_tokens is None else max_tokens
        if resolved_max_tokens is not None:
            payload["max_output_tokens"] = resolved_max_tokens
        if use_stream:
            payload["stream"] = True
        if instructions:
            payload["instructions"] = instructions

        resolved_effort = self.config.reasoning_effort if reasoning_effort is None else reasoning_effort
        if resolved_effort:
            payload["reasoning"] = {"effort": resolved_effort}

        resolved_temp = self.config.temperature if temperature is None else temperature
        if resolved_temp is not None:
            payload["temperature"] = resolved_temp

        if tools:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice

        payload.update(self.config.extra_body)
        return payload

    def _responses(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float | None,
        max_tokens: int | None,
        reasoning_effort: str | None,
        tools: list[dict[str, Any]] | None,
        tool_choice: str | dict[str, Any] | None,
        use_stream: bool,
    ) -> LLMResponse:
        payload = self._build_responses_payload(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            tools=tools,
            tool_choice=tool_choice,
            use_stream=use_stream,
        )
        if use_stream:
            return self._responses_stream(payload)

        raw = self._post_json(payload, self.config.responses_path)
        return self._parse_responses_payload(raw)

    def _parse_responses_payload(self, raw: dict[str, Any]) -> LLMResponse:
        content = raw.get("output_text") or ""
        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_calls: list[LLMToolCall] = []

        output_items = raw.get("output")
        if isinstance(output_items, list):
            for output_item in output_items:
                if not isinstance(output_item, dict):
                    continue
                item_type = output_item.get("type")
                if item_type == "function_call":
                    name = output_item.get("name")
                    if name:
                        call_id = output_item.get("call_id") or output_item.get("id")
                        tool_calls.append(
                            LLMToolCall(
                                call_id=str(call_id) if call_id else None,
                                name=str(name),
                                arguments=_parse_tool_arguments(output_item.get("arguments")),
                                raw=output_item,
                            )
                        )
                    continue

                if item_type == "reasoning":
                    for block_key in ("summary", "content"):
                        blocks = output_item.get(block_key)
                        if isinstance(blocks, list):
                            for part in blocks:
                                if isinstance(part, dict) and part.get("text"):
                                    reasoning_parts.append(str(part["text"]))
                    continue

                output_content = output_item.get("content")
                if not isinstance(output_content, list):
                    continue
                for part in output_content:
                    if not isinstance(part, dict):
                        continue
                    part_type = part.get("type")
                    if part_type in {"output_text", "text"}:
                        text_parts.append(str(part.get("text", "")))
                    elif part_type in {"reasoning_text", "summary_text"}:
                        reasoning_parts.append(str(part.get("text", "")))

        if not content:
            content = "".join(text_parts)
        reasoning = "\n".join(p for p in reasoning_parts if p)

        # Compatibility fallback if a gateway returned chat-completions JSON from /responses.
        if not content and not tool_calls and isinstance(raw.get("choices"), list) and raw["choices"]:
            return self._parse_chat_payload(raw)

        usage = LLMUsage.from_raw(raw.get("usage"))
        if not content and not tool_calls:
            if raw.get("status") == "incomplete":
                details = raw.get("incomplete_details") or {}
                reason = details.get("reason") if isinstance(details, dict) else None
                suffix = f" (reasoning_tokens={usage.reasoning_tokens})" if usage.reasoning_tokens else ""
                raise LLMTruncatedError(
                    f"Responses API output ended before final text (status=incomplete, reason={reason}){suffix}",
                    reason=str(reason) if reason is not None else None,
                    reasoning_tokens=usage.reasoning_tokens,
                    partial_reasoning=reasoning,
                )
            if raw.get("status") == "failed":
                err = raw.get("error")
                raise ValueError(f"Responses API returned status=failed: {err}")
            raise ValueError("Responses API result has no output_text, output content, or function call")

        return LLMResponse(
            content=content,
            reasoning=reasoning,
            model=raw.get("model") or self.config.model,
            provider=self.config.name,
            wire_api="responses",
            usage=usage,
            tool_calls=tool_calls,
            finish_reason=raw.get("status"),
            response_id=raw.get("id"),
            raw=raw,
        )

    def _responses_stream(self, payload: dict[str, Any]) -> LLMResponse:
        url = self._endpoint(self.config.responses_path)
        text_deltas: list[str] = []
        reasoning_deltas: list[str] = []
        final_payload: dict[str, Any] | None = None

        with self._client.stream("POST", url, json=payload, headers=self._headers()) as response:
            if response.status_code >= 400:
                response.read()
                self._raise_for_status(response)
            for event in _iter_sse_json(response):
                event_type = event.get("type")
                if event_type == "error" or isinstance(event.get("error"), dict):
                    raise RuntimeError(f"Responses API stream error from {url}: {event.get('error') or event}")
                if event_type == "response.output_text.delta" and event.get("delta"):
                    text_deltas.append(str(event["delta"]))
                elif event_type in {"response.reasoning_text.delta", "response.reasoning_summary_text.delta"} and event.get(
                    "delta"
                ):
                    reasoning_deltas.append(str(event["delta"]))
                elif event_type in {"response.completed", "response.incomplete", "response.failed"} and isinstance(
                    event.get("response"), dict
                ):
                    final_payload = event["response"]

        if final_payload is not None:
            parsed = self._parse_responses_payload(final_payload)
            if not parsed.content and text_deltas:
                parsed.content = "".join(text_deltas)
            if not parsed.reasoning and reasoning_deltas:
                parsed.reasoning = "".join(reasoning_deltas)
            return parsed

        content = "".join(text_deltas)
        reasoning = "".join(reasoning_deltas)
        if not content:
            raise ValueError("Responses API stream ended without output_text or completed payload")
        return LLMResponse(
            content=content,
            reasoning=reasoning,
            model=self.config.model,
            provider=self.config.name,
            wire_api="responses",
            finish_reason="completed",
            raw={"streamed": True},
        )

    # ------------------------------------------------------------------
    # Public chat entry point with retry + backoff
    # ------------------------------------------------------------------

    def _chat_once(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float | None,
        max_tokens: int | None,
        reasoning_effort: str | None,
        tools: list[dict[str, Any]] | None,
        tool_choice: str | dict[str, Any] | None,
        use_stream: bool,
    ) -> LLMResponse:
        if self.config.wire_api == "responses":
            return self._responses(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
                tools=tools,
                tool_choice=tool_choice,
                use_stream=use_stream,
            )
        return self._chat_completions(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            tools=tools,
            tool_choice=tool_choice,
            use_stream=use_stream,
        )

    def chat(
        self,
        messages: list[LLMMessage] | list[dict[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        stream: bool | None = None,
    ) -> LLMResponse:
        """Send messages with bounded exponential backoff for transient errors."""
        if not self.config.has_api_key:
            raise RuntimeError(
                f"Provider '{self.config.name}' is missing its API key "
                f"(set {self.config.expected_key_hint} in .env or environment)"
            )

        normalized = _normalize_messages(messages)
        use_stream = self.config.stream if stream is None else stream
        attempts = max(1, int(self.config.max_attempts))
        last_error: Exception | None = None

        for attempt in range(1, attempts + 1):
            start = time.monotonic()
            try:
                response = self._chat_once(
                    normalized,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    reasoning_effort=reasoning_effort,
                    tools=tools,
                    tool_choice=tool_choice,
                    use_stream=use_stream,
                )
                response.attempts = attempt
                response.latency_s = round(time.monotonic() - start, 3)
                if self.tracker is not None:
                    self.tracker.record(response)
                return response
            except Exception as error:
                last_error = error
                if attempt >= attempts or not _is_retryable_error(error):
                    raise
                delay = _compute_retry_delay(
                    error,
                    attempt=attempt,
                    base_backoff=self.config.retry_backoff_seconds,
                    max_backoff=self.config.max_backoff_seconds,
                )
                if delay > 0:
                    time.sleep(delay)

        assert last_error is not None
        raise last_error


class FailoverLLMClient:
    """Try configured providers in priority order and record every failure."""

    def __init__(
        self,
        clients: list[tuple[str, LLMClient]],
        *,
        skipped: list[dict[str, Any]] | None = None,
    ) -> None:
        if not clients:
            raise ValueError("FailoverLLMClient requires at least one client")
        self.clients = list(clients)
        self.skipped = list(skipped or [])

    def close(self) -> None:
        for _, client in self.clients:
            close_fn = getattr(client, "close", None)
            if callable(close_fn):
                close_fn()

    def __enter__(self) -> FailoverLLMClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def chat(
        self,
        messages: list[LLMMessage] | list[dict[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        stream: bool | None = None,
    ) -> LLMResponse:
        trace: list[dict[str, Any]] = list(self.skipped)
        for name, client in self.clients:
            try:
                response = client.chat(
                    messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    reasoning_effort=reasoning_effort,
                    tools=tools,
                    tool_choice=tool_choice,
                    stream=stream,
                )
                response.provider = response.provider or name
                response.fallback_trace = trace
                return response
            except Exception as error:
                trace.append(
                    {
                        "provider": name,
                        "error_type": type(error).__name__,
                        "error": str(error),
                    }
                )

        summary = "; ".join(f"{item['provider']}: {item['error_type']}: {item['error']}" for item in trace)
        raise RuntimeError(f"All LLM providers failed: {summary}")


class MockLLMClient:
    """Deterministic in-memory client for unit tests."""

    def __init__(
        self,
        responses: list[str | LLMResponse],
        *,
        model: str = "mock",
        provider: str = "mock",
    ) -> None:
        self.responses = list(responses)
        self.model = model
        self.provider = provider
        self.calls: list[list[LLMMessage]] = []

    def chat(
        self,
        messages: list[LLMMessage] | list[dict[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        stream: bool | None = None,
    ) -> LLMResponse:
        self.calls.append(_normalize_messages(messages))
        if not self.responses:
            raise RuntimeError("No mock LLM response left")
        item = self.responses.pop(0)
        if isinstance(item, LLMResponse):
            return item
        return LLMResponse(content=item, model=self.model, provider=self.provider)


# ----------------------------------------------------------------------
# Builders for frontieror.toml `[agent]` settings
# ----------------------------------------------------------------------


def load_provider_configs(settings: dict[str, Any]) -> dict[str, LLMConfig]:
    """Parse ``[agent.providers.*]`` from ``frontieror.toml`` settings."""
    raw_providers = settings.get("providers")
    configs: dict[str, LLMConfig] = {}

    if isinstance(raw_providers, dict) and raw_providers:
        for name, entry in raw_providers.items():
            if not isinstance(entry, dict):
                raise ValueError(f"[agent.providers.{name}] must be a TOML table")
            merged = {"name": name, "provider": entry.get("provider", name), **entry}
            configs[name] = LLMConfig.model_validate(merged)
        return configs

    # Backward-compatible fallback for starter configs with only `model = "..."` (OpenRouter).
    if settings.get("model"):
        configs["openrouter"] = LLMConfig(
            name="openrouter",
            provider="openrouter",
            model=str(settings["model"]),
        )
    return configs


def build_role_client(
    settings: dict[str, Any],
    role: str = "default",
    *,
    tracker: UsageTracker | None = None,
) -> LLMClient:
    """Build a failover client for a configured role, skipping providers without API keys."""
    configs = load_provider_configs(settings)
    if not configs:
        raise ValueError("No providers configured under [agent.providers] in frontieror.toml")

    roles = settings.get("roles")
    chain_names: list[str] | None = None
    if isinstance(roles, dict):
        selected = roles.get(role) or roles.get("default")
        if isinstance(selected, str):
            chain_names = [selected]
        elif isinstance(selected, list):
            chain_names = [str(item) for item in selected]
    if not chain_names:
        chain_names = list(configs.keys())

    active: list[tuple[str, LLMClient]] = []
    skipped: list[dict[str, Any]] = []
    for name in chain_names:
        if name not in configs:
            raise ValueError(f"Role '{role}' references unknown provider '{name}'")
        cfg = configs[name]
        if not cfg.has_api_key:
            skipped.append(
                {
                    "provider": name,
                    "error_type": "MissingAPIKey",
                    "error": f"{cfg.expected_key_hint} not set",
                }
            )
            continue
        active.append((name, OpenAICompatibleClient(cfg, tracker=tracker)))

    if not active:
        hints = ", ".join(f"{name} ({configs[name].expected_key_hint})" for name in chain_names)
        raise RuntimeError(f"No configured provider for role '{role}' has an API key set in .env: {hints}")

    if len(active) == 1 and not skipped:
        return active[0][1]
    return FailoverLLMClient(active, skipped=skipped)


# ----------------------------------------------------------------------
# Internal helpers
# ----------------------------------------------------------------------


def _as_int(value: Any) -> int:
    try:
        return int(value) if value is not None else 0
    except (TypeError, ValueError):
        return 0


def _normalize_messages(messages: list[LLMMessage] | list[dict[str, Any]]) -> list[LLMMessage]:
    result: list[LLMMessage] = []
    for msg in messages:
        if isinstance(msg, LLMMessage):
            result.append(msg)
        else:
            result.append(LLMMessage.model_validate(msg))
    return result


def _extract_text_content(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]))
        return "".join(parts)
    return str(value)


def _parse_tool_arguments(value: Any) -> dict[str, Any] | str | None:
    if value is None:
        return None
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            return value
        return parsed if isinstance(parsed, dict) else value
    return str(value)


def _parse_chat_tool_calls(raw_calls: Any) -> list[LLMToolCall]:
    calls: list[LLMToolCall] = []
    if not isinstance(raw_calls, list):
        return calls
    for item in raw_calls:
        if not isinstance(item, dict):
            continue
        function = item.get("function") or {}
        if not isinstance(function, dict) or not function.get("name"):
            continue
        calls.append(
            LLMToolCall(
                call_id=str(item["id"]) if item.get("id") else None,
                name=str(function["name"]),
                arguments=_parse_tool_arguments(function.get("arguments")),
                raw=item,
            )
        )
    return calls


def _iter_sse_json(response: httpx.Response):
    """Yield decoded JSON payloads from a Server-Sent Events stream."""
    for raw_line in response.iter_lines():
        line = raw_line.strip()
        if not line or line.startswith(":"):
            continue
        if not line.startswith("data:"):
            continue
        data_str = line[5:].strip()
        if not data_str or data_str == "[DONE]":
            continue
        try:
            payload = json.loads(data_str)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            yield payload


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    stripped = value.strip()
    try:
        return max(0.0, float(stripped))
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(stripped)
        return max(0.0, dt.timestamp() - time.time())
    except (TypeError, ValueError):
        return None


def _is_retryable_error(error: Exception) -> bool:
    if isinstance(error, LLMTruncatedError):
        return False
    if isinstance(error, (httpx.ConnectError, httpx.TimeoutException, httpx.RemoteProtocolError, httpx.ReadError)):
        return True
    if isinstance(error, LLMHTTPError):
        return error.status_code in {408, 429} or error.status_code >= 500
    if isinstance(error, ValueError):
        msg = str(error).lower()
        if "status=failed" in msg:
            return False
        return (
            "invalid json" in msg
            or "does not contain choices" in msg
            or "neither text nor tool calls" in msg
            or "no output_text" in msg
        )
    return False


def _compute_retry_delay(
    error: Exception,
    *,
    attempt: int,
    base_backoff: float,
    max_backoff: float,
) -> float:
    if isinstance(error, LLMHTTPError) and error.retry_after is not None:
        return min(max_backoff, error.retry_after)
    exp = max(0.0, float(base_backoff)) * (2 ** (attempt - 1))
    jitter = random.uniform(0.0, 0.25 * exp) if exp > 0 else 0.0
    return min(max_backoff, exp + jitter)


# ----------------------------------------------------------------------
# Lightweight CLI connectivity probe: `uv run python -m agent.llm`
# ----------------------------------------------------------------------


def _probe_cli(argv: list[str] | None = None) -> int:
    from frontieror.config import load_env, load_project

    parser = argparse.ArgumentParser(description="Verify FrontierOR LLM provider connectivity.")
    parser.add_argument("--provider", help="Probe only this named provider from frontieror.toml.")
    parser.add_argument("--role", help="Probe via a role failover chain (e.g. default, planner, coder).")
    parser.add_argument("--stream", action="store_true", help="Force streaming mode on.")
    parser.add_argument("--no-stream", action="store_true", help="Force streaming mode off.")
    parser.add_argument("--list-models", action="store_true", help="Also query GET /models.")
    parser.add_argument("--single-turn", action="store_true", help="Skip the 2-turn conversation check.")
    args = parser.parse_args(argv)
    stream_override: bool | None = True if args.stream else (False if args.no_stream else None)

    project = load_project()
    load_env(project.root)
    configs = load_provider_configs(project.agent)

    if args.role:
        tracker = UsageTracker()
        client = build_role_client(project.agent, role=args.role, tracker=tracker)
        try:
            resp = client.chat(
                [LLMMessage(role="user", content="Reply with exactly: OK")],
                max_tokens=2048,
                reasoning_effort="low",
                stream=stream_override,
            )
            print(
                f"[PASS] role={args.role} -> provider={resp.provider} model={resp.model} "
                f"wire={resp.wire_api} latency={resp.latency_s}s "
                f"tokens(in={resp.usage.input_tokens}, out={resp.usage.output_tokens}, "
                f"reason={resp.usage.reasoning_tokens}) content={resp.content!r}"
            )
            if resp.fallback_trace:
                print(f"       fallback_trace={resp.fallback_trace}")
            return 0
        finally:
            close_fn = getattr(client, "close", None)
            if callable(close_fn):
                close_fn()

    targets = [args.provider] if args.provider else list(configs.keys())
    any_failed = False
    for name in targets:
        if name not in configs:
            print(f"[FAIL] Unknown provider '{name}'. Configured: {', '.join(configs)}")
            any_failed = True
            continue
        cfg = configs[name]
        if not cfg.has_api_key:
            print(f"[SKIP] {name} ({cfg.model}, {cfg.wire_api}): {cfg.expected_key_hint} not set")
            continue

        with OpenAICompatibleClient(cfg) as client:
            if args.list_models:
                try:
                    models = client.list_models()
                    preview = ", ".join(models[:15]) + (" ..." if len(models) > 15 else "")
                    print(f"[INFO] {name} /models ({len(models)}): {preview}")
                except Exception as err:
                    print(f"[WARN] {name} /models failed: {err}")

            try:
                probe_effort = "low" if cfg.reasoning_effort else None
                r1 = client.chat(
                    [
                        LLMMessage(role="system", content="You are a concise test assistant."),
                        LLMMessage(role="user", content="Reply with exactly: OK"),
                    ],
                    max_tokens=2048,
                    reasoning_effort=probe_effort,
                    stream=stream_override,
                )
                print(
                    f"[PASS] {name} turn1 ({r1.wire_api}, {r1.model}, {r1.latency_s}s, "
                    f"in={r1.usage.input_tokens}, out={r1.usage.output_tokens}, "
                    f"reason={r1.usage.reasoning_tokens}): {r1.content.strip()!r}"
                )
                if not args.single_turn:
                    r2 = client.chat(
                        [
                            LLMMessage(role="system", content="You are a concise test assistant."),
                            LLMMessage(role="user", content="Reply with exactly: OK"),
                            LLMMessage(role="assistant", content=r1.content.strip() or "OK"),
                            LLMMessage(role="user", content="Now reply with exactly: OK2"),
                        ],
                        max_tokens=2048,
                        reasoning_effort=probe_effort,
                        stream=stream_override,
                    )
                    print(
                        f"[PASS] {name} turn2 ({r2.wire_api}, {r2.latency_s}s, "
                        f"in={r2.usage.input_tokens}, out={r2.usage.output_tokens}): {r2.content.strip()!r}"
                    )
            except Exception as err:
                print(f"[FAIL] {name} ({cfg.wire_api}, {cfg.model}): {err}")
                any_failed = True

    return 1 if any_failed else 0


if __name__ == "__main__":
    sys.exit(_probe_cli())
