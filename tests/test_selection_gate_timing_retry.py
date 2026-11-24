import json
from datetime import datetime, timezone

import httpx
import pytest

from ssa.agent_loop import LoopLimits, RunTimer, run_agent
from ssa.llm_client import InfraError, LLMError, OpenRouterChat
from ssa.logger import TraceLogger, read_trace
from ssa.retry import retry_after_seconds, retry_delay
from ssa.sandbox import ExecResult, Sandbox
from ssa.tools import ToolRegistry


class FakeSandbox:
    def __init__(self):
        self.key = None
        self.commands = []

    def set_repro_api_key(self, key):
        self.key = key

    def run(self, command, timeout_s=None):
        self.commands.append((command, timeout_s))
        return ExecResult(command, 0, "ok", "", False, 0.01)


class FakeLLM:
    def __init__(self, client):
        self.client = client

    def chat(self, messages, tools=None, tool_choice=None, phase=None):
        return self.client.chat(messages, tools=tools, tool_choice=tool_choice, phase=phase)


def test_preselection_long_shell_is_refused_and_traced(tmp_path):
    logger = TraceLogger(tmp_path, "gate")
    sandbox = FakeSandbox()
    registry = ToolRegistry(tmp_path, sandbox, logger, default_timeout_s=900, max_timeout_s=1800)
    out = registry.call("run_shell", {"command": "long task", "timeout_s": 901})
    assert not out.ok and "Call select_target_model" in out.text
    assert sandbox.commands == []
    logger.close()
    errors = [r["payload"] for r in read_trace(tmp_path / "trace.jsonl") if r["type"] == "error"]
    assert any(e["where"] == "gate" for e in errors)


def test_repro_key_is_absent_until_model_selected(tmp_path):
    logger = TraceLogger(tmp_path, "key-gate")
    sandbox = FakeSandbox()
    state = {}
    registry = ToolRegistry(tmp_path, sandbox, logger, default_timeout_s=900, max_timeout_s=1800,
                            run_state=state,
                            target_model_override="PaperLM",
                            on_target_selected=lambda choice: sandbox.set_repro_api_key("REPRO-ONLY-KEY"))
    assert sandbox.key is None
    registry.call("select_target_model", {"candidates": [{"model": "PaperLM", "source": "Table 1"}]})
    assert sandbox.key == "REPRO-ONLY-KEY"
    logger.close()


def test_sandbox_never_receives_agent_key_and_delays_repro_env(tmp_path, monkeypatch):
    monkeypatch.setattr("ssa.sandbox.shutil.which", lambda _: "/usr/bin/bwrap")
    sandbox = Sandbox(tmp_path, None, repro_api_key_env="OPENROUTER_API_KEY_REPRO")
    before = " ".join(sandbox.argv("true"))
    assert "OPENROUTER_API_KEY_REPRO" not in before
    sandbox.set_repro_api_key("REPRO-ONLY-KEY")
    after = " ".join(sandbox.argv("true"))
    assert "OPENROUTER_API_KEY_REPRO" in after and "REPRO-ONLY-KEY" in after
    assert "AGENT-ONLY-KEY" not in before + after


def test_run_timer_excludes_pause_and_checkpoint_wait(tmp_path):
    now = [100.0]
    timer = RunTimer(clock=lambda: now[0])
    now[0] += 3
    with timer.pause():
        now[0] += 20
    now[0] += 5
    assert timer.elapsed == pytest.approx(28)
    assert timer.paused_s == pytest.approx(20)
    assert timer.active_elapsed == pytest.approx(8)

    now = [200.0]
    timer = RunTimer(clock=lambda: now[0])
    logger = TraceLogger(tmp_path / "checkpoint", "checkpoint")
    from ssa.agent_loop import Checkpoints
    cp = Checkpoints(logger, mode="interactive", input_fn=lambda prompt: (now.__setitem__(0, now[0] + 15) or "yes"),
                     timer=timer)
    cp.ask("proceed", "Start?", default="no")
    assert timer.elapsed == pytest.approx(15)
    assert timer.paused_s == pytest.approx(15)
    assert timer.active_elapsed == pytest.approx(0)
    logger.close()


def test_retry_delay_schedule_retry_after_and_cap():
    high_jitter = lambda low, high: high
    assert retry_delay(attempt=1, base_s=10, max_s=120, random_fn=high_jitter) == pytest.approx(12)
    assert retry_delay(attempt=2, base_s=10, max_s=120, random_fn=high_jitter) == pytest.approx(24)
    assert retry_delay(attempt=5, base_s=10, max_s=120, random_fn=high_jitter) == pytest.approx(144)
    assert retry_delay(attempt=1, base_s=10, max_s=120, retry_after="30",
                       random_fn=lambda low, high: 0) == pytest.approx(30)
    assert retry_delay(attempt=1, base_s=10, max_s=120, retry_after="999",
                       random_fn=lambda low, high: 0) == pytest.approx(240)
    assert retry_after_seconds("10") == pytest.approx(10)
    date = "Tue, 24 Nov 2026 00:00:10 GMT"
    parsed = retry_after_seconds(date, now=datetime(2026, 11, 24, 0, 0, 0, tzinfo=timezone.utc))
    assert parsed == pytest.approx(10)


def _chat(tmp_path, responses, retry_cfg, sleeps):
    iterator = iter(responses)
    calls = []

    def handler(request):
        calls.append(request)
        status, headers, body = next(iterator)
        return httpx.Response(status, headers=headers, json=body)

    logger = TraceLogger(tmp_path, "retry", secrets=["agent-secret"])
    client = OpenRouterChat(
        api_key="agent-secret", model="test/model",
        provider_cfg={"order": ["provider-a"], "allow_fallbacks": False,
                      "require_parameters": True},
        logger=logger, retry_cfg=retry_cfg, sleep=sleeps.append,
        random_fn=lambda low, high: 0,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    return client, calls, logger


def _ok(provider="Provider-A"):
    return 200, {}, {"id": "g1", "model": "test/model", "provider": provider,
                     "choices": [{"message": {"content": "done"}, "finish_reason": "stop"}],
                     "usage": {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0.0}}


def test_retry_after_logged_and_retry_does_not_add_agent_step_or_tool_call(tmp_path):
    sleeps = []
    client, calls, logger = _chat(tmp_path,
        [(429, {"Retry-After": "30"}, {"error": {"code": 429, "message": "rate limit"}}), _ok()],
        {"max_attempts": 2, "base_s": 10, "max_s": 120, "honor_retry_after": True}, sleeps)
    registry = ToolRegistry(tmp_path, None, logger)
    outcome = run_agent(llm=FakeLLM(client), tools=registry, logger=logger, task_card="task",
                        limits=LoopLimits(max_steps=2, wall_clock_s=100))
    assert outcome.stop_reason == "completed" and outcome.steps == 1 and outcome.tool_calls == 0
    assert len(calls) == 2 and sleeps == [30]
    assert client.retry_wait_s == pytest.approx(30)
    logger.close()
    retries = [r["payload"] for r in read_trace(tmp_path / "trace.jsonl") if r["type"] == "llm_retry"]
    assert retries[0]["status_code"] == 429 and retries[0]["retry_after"] == "30"
    assert retries[0]["sleep_s"] == 30


def test_retry_exhaustion_is_infra_error_and_400_is_not_retried(tmp_path):
    sleeps = []
    client, calls, logger = _chat(tmp_path,
        [(503, {}, {"error": {"message": "upstream unavailable"}})] * 2,
        {"max_attempts": 2, "base_s": 10, "max_s": 120, "honor_retry_after": True}, sleeps)
    with pytest.raises(InfraError) as exc:
        client.chat([{"role": "user", "content": "hi"}])
    assert exc.value.last_status == 503 and len(calls) == 2 and sleeps == [10]
    logger.close()
    errors = [r["payload"] for r in read_trace(tmp_path / "trace.jsonl") if r["type"] == "error"]
    assert any(e.get("where") == "llm_client" and e.get("attempts") == 2 and e.get("last_status") == 503
               for e in errors)

    sleeps = []
    client, calls, logger = _chat(tmp_path / "bad-request",
        [(400, {}, {"error": {"message": "invalid request"}})],
        {"max_attempts": 5, "base_s": 10, "max_s": 120, "honor_retry_after": True}, sleeps)
    with pytest.raises(LLMError) as bad:
        client.chat([{"role": "user", "content": "hi"}])
    assert not isinstance(bad.value, InfraError) and len(calls) == 1 and sleeps == []
    logger.close()
