"""OpenRouter chat client for the agent LLM (shared by single- and multi-agent runs).

- Pins one provider (no fallbacks) and requires support for every request parameter.
- Records per-call usage/cost through CostMeter.
- Retries transient failures with exponential backoff; fails fast on permanent ones.
- Rejects responses served by a provider outside the pin (strict mode).
The API key is only placed in the Authorization header and is never logged.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from typing import Any, Callable

import httpx

from .cost_meter import CostMeter
from .logger import TraceLogger

RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529}


class LLMError(RuntimeError):
    pass


class ProviderMismatch(LLMError):
    pass


def norm_provider(name: str) -> str:
    """'DeepInfra', 'deepinfra', 'deepinfra/fp8' -> 'deepinfra'."""
    return re.sub(r"[^a-z0-9]", "", str(name).split("/")[0].lower())


def _int(x: Any) -> int | None:
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


class OpenRouterChat:
    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        provider_cfg: dict[str, Any],
        logger: TraceLogger,
        meter: CostMeter | None = None,
        base_url: str = "https://openrouter.ai/api/v1",
        temperature: float = 0.0,
        max_tokens: int = 8192,
        timeout_s: float = 300.0,
        max_retries: int = 5,
        backoff_base_s: float = 2.0,
        backoff_max_s: float = 60.0,
        strict_provider: bool = True,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not api_key:
            raise LLMError("agent API key is empty")
        order = list((provider_cfg or {}).get("order") or [])
        if not order:
            raise LLMError("agent_llm.provider.order is empty: pin a provider first")
        self._key = api_key
        self.model = model
        self.logger = logger
        self.meter = meter
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.backoff_base_s = backoff_base_s
        self.backoff_max_s = backoff_max_s
        self.strict_provider = strict_provider
        self._client = client or httpx.Client(timeout=timeout_s)
        self._sleep = sleep
        self.provider: dict[str, Any] = {
            "order": order,
            "allow_fallbacks": bool(provider_cfg.get("allow_fallbacks", False)),
            "require_parameters": bool(provider_cfg.get("require_parameters", True)),
        }
        if provider_cfg.get("quantizations"):
            self.provider["quantizations"] = list(provider_cfg["quantizations"])
        self._allowed = {norm_provider(p) for p in order}
        self.calls = 0
        self.retries = 0

    # ------------------------------------------------------------ request
    def build_body(self, messages: list[dict], tools: list[dict] | None = None,
                   tool_choice: Any = None) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "provider": dict(self.provider),
            "usage": {"include": True},
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = tool_choice or "auto"
        return body

    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             tool_choice: Any = None, phase: str | None = None) -> dict[str, Any]:
        body = self.build_body(messages, tools, tool_choice)
        self.calls += 1
        n = self.calls
        digest = hashlib.sha256(json.dumps(messages, sort_keys=True, ensure_ascii=False,
                                           default=str).encode("utf-8")).hexdigest()
        self.logger.log("llm_request", {
            "n": n, "model": self.model, "provider": self.provider,
            "n_messages": len(messages), "messages_sha256": digest,
            "n_tools": len(tools or []), "temperature": self.temperature,
            "max_tokens": self.max_tokens})
        headers = {"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"}
        last = ""
        for attempt in range(1, self.max_retries + 2):
            t0 = time.monotonic()
            data: dict[str, Any] | None = None
            try:
                r = self._client.post(f"{self.base_url}/chat/completions", json=body, headers=headers)
            except httpx.TransportError as exc:          # includes timeouts
                last = f"{type(exc).__name__}: {exc}"
            else:
                try:
                    payload = r.json()
                except ValueError:
                    payload = None
                err = payload.get("error") if isinstance(payload, dict) else None
                if r.status_code >= 400 or err:
                    code = r.status_code if r.status_code >= 400 else _int(
                        err.get("code") if isinstance(err, dict) else None)
                    msg = err.get("message") if isinstance(err, dict) else (err or r.text[:300])
                    last = f"HTTP {code}: {msg}"
                    if code not in RETRY_STATUS:
                        self.logger.error("llm_client", last, n=n, attempt=attempt)
                        raise LLMError(last)
                elif not isinstance(payload, dict) or not payload.get("choices"):
                    last = "response has no choices"
                else:
                    data = payload
            if data is not None:
                return self._accept(data, n, attempt, time.monotonic() - t0, phase)
            if attempt > self.max_retries:
                break
            delay = min(self.backoff_base_s * 2 ** (attempt - 1), self.backoff_max_s)
            self.retries += 1
            self.logger.log("llm_retry", {"n": n, "attempt": attempt, "reason": last, "sleep_s": delay})
            self._sleep(delay)
        self.logger.error("llm_client", f"gave up: {last}", n=n, attempts=self.max_retries + 1)
        raise LLMError(f"gave up after {self.max_retries + 1} attempts: {last}")

    # ------------------------------------------------------------ response
    def _accept(self, data: dict[str, Any], n: int, attempt: int, latency: float,
                phase: str | None) -> dict[str, Any]:
        if self.meter:
            self.meter.record_agent_call(data, phase or self.logger.phase)   # cost first, even if rejected
        choice = data["choices"][0]
        msg = choice.get("message") or {}
        served = data.get("provider")
        self.logger.log("llm_response", {
            "n": n, "attempt": attempt, "latency_s": round(latency, 3),
            "id": data.get("id"), "model": data.get("model"), "provider": served,
            "finish_reason": choice.get("finish_reason"),
            "content": msg.get("content"), "reasoning": msg.get("reasoning"),
            "tool_calls": msg.get("tool_calls"), "usage": data.get("usage")})
        if norm_provider(served or "") not in self._allowed:
            text = f"served by '{served}', pinned {self.provider['order']}"
            self.logger.error("llm_client", "provider mismatch: " + text, n=n)
            if self.strict_provider:
                raise ProviderMismatch(text)
        return data


def from_config(cfg: dict[str, Any], api_key: str, logger: TraceLogger,
                meter: CostMeter | None = None) -> OpenRouterChat:
    a = cfg["agent_llm"]
    return OpenRouterChat(
        api_key=api_key, model=a["model"], provider_cfg=a["provider"], logger=logger, meter=meter,
        base_url=cfg["cost"]["openrouter_base_url"],
        temperature=a.get("temperature", 0.0), max_tokens=a.get("max_tokens", 8192),
        timeout_s=a.get("request_timeout_s", 300), max_retries=a.get("max_retries", 5),
        backoff_base_s=a.get("backoff_base_s", 2), backoff_max_s=a.get("backoff_max_s", 60),
        strict_provider=a.get("strict_provider", True))
