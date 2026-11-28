import shutil

import pytest

from ssa.logger import TraceLogger
from ssa.sandbox import ExecResult, Sandbox
from ssa.tools import ToolRegistry

AGENT = "sk-or-v1-AGENT-ONLY-0123456789abcdef"
REPRO = "sk-or-v1-REPRO-ONLY-0123456789abcdef"
PROBE = ("cat /proc/1/environ; echo; cat /proc/self/environ; echo; "
         "tr '\\0' ' ' < /proc/1/cmdline; echo; env")


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bwrap not installed")
def test_agent_key_never_visible_inside_real_sandbox(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", AGENT)
    monkeypatch.setenv("OPENROUTER_API_KEY_REPRO", REPRO)
    sb = Sandbox(tmp_path, None, repro_api_key_env="OPENROUTER_API_KEY")
    before = sb.run(PROBE)
    assert before.exit_code == 0, before.stderr
    assert AGENT not in before.stdout + before.stderr
    assert REPRO not in before.stdout + before.stderr
    sb.set_repro_api_key(REPRO)
    after = sb.run(PROBE)
    assert AGENT not in after.stdout + after.stderr
    assert f"OPENROUTER_API_KEY={REPRO}" in after.stdout
    assert "OPENROUTER_API_KEY_REPRO" not in after.stdout


class LeakySandbox:
    def run(self, command, timeout_s=None):
        return ExecResult(command, 0, f"OPENROUTER_API_KEY={REPRO}\nother={AGENT}\n", AGENT, False, 0.0)


def test_tool_output_files_are_redacted(tmp_path):
    run_dir = tmp_path / "run"
    logger = TraceLogger(run_dir, "redact", secrets=[AGENT, REPRO])
    reg = ToolRegistry(tmp_path, LeakySandbox(), logger, output_dir=run_dir / "tool_outputs")
    out = reg.call("run_shell", {"command": "env"})
    logger.close()
    files = list((run_dir / "tool_outputs").iterdir())
    assert {f.suffix for f in files} == {".stdout", ".stderr"}
    for f in files:
        text = f.read_text()
        assert AGENT not in text and REPRO not in text and "***REDACTED***" in text
    assert out.meta["stdout_file"]
    trace = (run_dir / "trace.jsonl").read_text()
    assert AGENT not in trace and REPRO not in trace
