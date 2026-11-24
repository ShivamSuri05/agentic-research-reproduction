import json

import httpx
import pytest

from ssa.cost_meter import CostMeter
from ssa.llm_client import InfraError, LLMError, OpenRouterChat, ProviderMismatch, norm_provider
from ssa.logger import TraceLogger, read_trace

KEY = "sk-or-v1-testkey-0123456789"
PIN = {"order": ["deepinfra"], "allow_fallbacks": False, "require_parameters": True}
MSGS = [{"role": "user", "content": "x"}]


def ok_body(provider="DeepInfra", cost=0.0001):
    return {"id": "gen-1", "model": "m", "provider": provider,
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "hi"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "cost": cost}}


def make(tmp_path, responses, pin=PIN, max_attempts=4, retry_cfg=None):
    seen, sleeps = [], []
    it = iter(responses)

    def handler(req):
        seen.append(json.loads(req.content))
        status, body = next(it)
        return httpx.Response(status, json=body)

    lg = TraceLogger(tmp_path, "t", secrets=[KEY])
    meter = CostMeter(None, None, logger=lg)
    c = OpenRouterChat(api_key=KEY, model="m", provider_cfg=pin, logger=lg, meter=meter,
                       retry_cfg=retry_cfg or {"max_attempts": max_attempts, "base_s": 1,
                                               "max_s": 60, "honor_retry_after": True},
                       client=httpx.Client(transport=httpx.MockTransport(handler)),
                       sleep=sleeps.append, random_fn=lambda low, high: 0.0)
    return c, seen, sleeps, lg, meter


def trace_types(tmp_path, lg):
    lg.close()
    return [r["type"] for r in read_trace(tmp_path / "trace.jsonl")]


def test_requires_pin(tmp_path):
    with pytest.raises(LLMError):
        make(tmp_path, [], pin={"order": []})


def test_body_has_pin_usage_and_tools(tmp_path):
    c, seen, _, _, _ = make(tmp_path, [(200, ok_body())])
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}]
    c.chat(MSGS, tools=tools)
    b = seen[0]
    assert b["provider"]["order"] == ["deepinfra"] and b["provider"]["allow_fallbacks"] is False
    assert b["provider"]["require_parameters"] is True and b["usage"] == {"include": True}
    assert b["tools"] == tools and b["tool_choice"] == "auto"


def test_retries_transient_then_succeeds(tmp_path):
    c, seen, sleeps, lg, _ = make(tmp_path, [(429, {"error": {"code": 429, "message": "rate"}}),
                                            (503, {}), (200, ok_body())])
    out = c.chat(MSGS)
    assert out["choices"][0]["message"]["content"] == "hi"
    assert len(seen) == 3 and sleeps == [1, 2]
    assert trace_types(tmp_path, lg).count("llm_retry") == 2


def test_non_retryable_fails_fast(tmp_path):
    c, seen, _, _, _ = make(tmp_path, [(400, {"error": {"message": "bad request"}})])
    with pytest.raises(LLMError):
        c.chat(MSGS)
    assert len(seen) == 1


def test_error_in_200_body_is_retried(tmp_path):
    c, seen, _, _, _ = make(tmp_path, [(200, {"error": {"code": 502, "message": "upstream"}}),
                                      (200, ok_body())])
    c.chat(MSGS)
    assert len(seen) == 2


def test_gives_up_after_max_retries(tmp_path):
    c, seen, _, _, _ = make(tmp_path, [(500, {})] * 4, max_attempts=4)
    with pytest.raises(InfraError, match="gave up"):
        c.chat(MSGS)
    assert len(seen) == 4


def test_provider_mismatch_rejected_but_cost_recorded(tmp_path):
    c, _, _, lg, meter = make(tmp_path, [(200, ok_body(provider="Together"))])
    with pytest.raises(ProviderMismatch):
        c.chat(MSGS)
    assert len(meter.calls) == 1
    lg.close()
    records = list(read_trace(tmp_path / "trace.jsonl"))
    assert any(r["type"] == "error" and r["payload"]["where"] == "provider_mismatch"
               for r in records)


def test_cost_recorded_and_key_never_logged(tmp_path):
    c, _, _, lg, meter = make(tmp_path, [(200, ok_body(cost=0.0002))])
    c.chat(MSGS)
    assert meter.agent_cost_from_calls() == pytest.approx(0.0002)
    lg.close()
    assert KEY not in (tmp_path / "trace.jsonl").read_text()


def test_norm_provider():
    assert norm_provider("DeepInfra") == norm_provider("deepinfra/fp8") == "deepinfra"
    assert norm_provider("Google Vertex") == norm_provider("google-vertex")
