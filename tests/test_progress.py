import time

from ssa.logger import TraceLogger
from ssa.progress import ProgressReporter


class Lines(list):
    def __call__(self, *args, **kwargs):
        self.append(" ".join(str(a) for a in args))


def test_one_line_per_event_with_step_time_and_cost():
    now = [0.0]
    out = Lines()
    r = ProgressReporter(out, clock=lambda: now[0], heartbeat_s=3600)
    r("agent_start", {"limits": {"max_steps": 120}})
    now[0] = 250
    r("agent_step", {"step": 12})
    r("agent_llm_usage", {"prompt_tokens": 41000, "completion_tokens": 230, "cost_usd": 0.0021})
    r("llm_response", {"latency_s": 7.25, "tool_calls": [{"id": "a"}]})
    r("tool_call", {"name": "run_shell", "arguments": '{"command": "cd /workspace/repo &&\\n pip install -e ."}'})
    r("tool_result", {"name": "run_shell", "ok": True, "exit_code": 0, "timed_out": False, "duration_s": 8.24})
    r("llm_retry", {"attempt": 1, "reason": "HTTP 429: rate limited", "sleep_s": 10.4})
    r("error", {"where": "gate", "message": "Call select_target_model before running long commands."})
    r("agent_end", {"stop_reason": "completed", "steps": 12, "tool_calls": 15})
    assert out == [
        "agent started (max 120 steps)",
        "[step 12/120 | 4m10s | $0.000] thinking ...",
        "      LLM replied in 7.2s: 1 tool call(s) | 41000 in / 230 out tok | $0.0021",
        "[step 12/120 | 4m10s | $0.002] -> run_shell: cd /workspace/repo && pip install -e .",
        "      done: exit 0 (8.2s)",
        "      retry 1 (agent LLM): HTTP 429: rate limited - waiting 10s",
        "      ! gate: Call select_target_model before running long commands.",
        "agent stopped: completed after 12 steps, 15 tool calls, 4m10s active, $0.002 agent LLM",
    ]


def test_tool_summaries_and_errors():
    out = Lines()
    r = ProgressReporter(out, heartbeat_s=3600)
    r("tool_call", {"name": "run_python", "arguments": {"code": "# c\nimport json\nprint(1)\n"}})
    r("tool_result", {"name": "run_python", "ok": False, "exit_code": None, "timed_out": True, "duration_s": 900})
    r("tool_call", {"name": "read_file", "arguments": {"path": "/workspace/paper/paper.txt"}})
    r("tool_result", {"name": "read_file", "ok": False, "text": "ERROR: file not found"})
    r("tool_call", {"name": "select_target_model", "arguments": {"candidates": [{}, {}, {}]}})
    r("tool_result", {"name": "select_target_model", "ok": True, "target_model": {"model": "M-13b"}})
    r("llm_response", {"latency_s": 3, "tool_calls": []})
    assert "-> run_python: 3-line script: import json" in out[0]
    assert out[1] == "      done: TIMED OUT (900.0s)"
    assert out[2].endswith("-> read_file: /workspace/paper/paper.txt")
    assert out[3] == "      error: ERROR: file not found"
    assert out[4].endswith("3 candidate models (your choice is needed)")
    assert out[5] == "      target model: M-13b"
    assert "final answer" in out[6]


def test_uses_active_time_from_run_timer():
    class Timer:
        active_elapsed = 3725.0

    out = Lines()
    r = ProgressReporter(out, timer=Timer())
    r("agent_step", {"step": 1})
    assert out[0].startswith("[step 1 | 1h02m |")


def test_heartbeat_while_command_runs_and_stops_after():
    out = Lines()
    r = ProgressReporter(out, heartbeat_s=0.02)
    r("tool_call", {"name": "run_shell", "arguments": {"command": "python3 eval.py"}})
    time.sleep(0.15)
    r("tool_result", {"name": "run_shell", "ok": True, "exit_code": 0, "duration_s": 0.15})
    beats = [line for line in out if "still running run_shell" in line]
    assert beats
    n = len(out)
    time.sleep(0.08)
    assert len(out) == n


def test_logger_listener_gets_redacted_payload_and_cannot_break_logging(tmp_path):
    seen = []
    lg = TraceLogger(tmp_path, "r", secrets=["SECRET-KEY-123456"])
    lg.add_listener(lambda e, p: seen.append((e, p)))
    lg.add_listener(lambda e, p: 1 / 0)
    lg.log("tool_call", {"name": "run_shell", "arguments": {"command": "echo SECRET-KEY-123456"}})
    lg.close()
    assert seen == [("tool_call", {"name": "run_shell", "arguments": {"command": "echo ***REDACTED***"}})]
