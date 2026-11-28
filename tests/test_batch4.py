import json
import os
import shutil

import pytest

from ssa.logger import TraceLogger, read_trace
from ssa.sandbox import Sandbox
from ssa.tools import TOOL_SCHEMAS, ToolRegistry

HAS_BWRAP = shutil.which("bwrap") is not None
needs_bwrap = pytest.mark.skipif(not HAS_BWRAP, reason="bwrap not installed")


@pytest.fixture
def env(tmp_path):
    ws = tmp_path / "ws"
    (ws / "repo").mkdir(parents=True)
    (ws / "paper").mkdir()
    (ws / "paper" / "paper.txt").write_text("line1\nline2\nline3\n")
    (ws / "repo" / "a.py").write_text("x = 1\ny = 2\n")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("SECRET")
    os.symlink(outside, ws / "repo" / "link")
    run_dir = tmp_path / "run"
    lg = TraceLogger(run_dir, "t")
    sb = Sandbox(ws, "DUMMY-REPRO-KEY-123", repro_api_key_env="OPENROUTER_API_KEY") if HAS_BWRAP else None
    reg = ToolRegistry(ws, sb, lg, default_timeout_s=30, max_timeout_s=30,
                       output_dir=run_dir / "tool_outputs")
    yield reg, ws, run_dir
    lg.close()


def test_schema_names_match_handlers(env):
    reg, _, _ = env
    assert {s["function"]["name"] for s in TOOL_SCHEMAS} == set(reg._handlers)


def test_read_file_paging(env):
    reg, _, _ = env
    out = reg.call("read_file", json.dumps({"path": "/workspace/paper/paper.txt", "start_line": 2, "max_lines": 1}))
    assert out.ok and "2| line2" in out.text and "line1" not in out.text
    assert "start_line=3" in out.text


def test_relative_path(env):
    reg, _, _ = env
    assert reg.call("read_file", {"path": "repo/a.py"}).ok


def test_path_escapes_blocked(env):
    reg, _, _ = env
    for p in ["/etc/passwd", "../outside/secret.txt", "/workspace/../outside/secret.txt", "repo/link/secret.txt"]:
        out = reg.call("read_file", {"path": p})
        assert not out.ok and "SECRET" not in out.text, p


def test_paper_is_read_only(env):
    reg, _, _ = env
    assert not reg.call("write_file", {"path": "paper/x.txt", "content": "x"}).ok
    assert not reg.call("edit_file", {"path": "paper/paper.txt", "old_text": "line1", "new_text": "X"}).ok


def test_write_and_edit(env):
    reg, ws, _ = env
    assert reg.call("write_file", {"path": "repo/new.txt", "content": "a\nb\n"}).ok
    assert reg.call("edit_file", {"path": "repo/new.txt", "old_text": "b", "new_text": "c"}).ok
    assert (ws / "repo" / "new.txt").read_text() == "a\nc\n"
    assert "not found" in reg.call("edit_file", {"path": "repo/new.txt", "old_text": "z", "new_text": "q"}).text
    reg.call("write_file", {"path": "repo/dup.txt", "content": "aa"})
    assert "2 times" in reg.call("edit_file", {"path": "repo/dup.txt", "old_text": "a", "new_text": "b"}).text


def test_list_files_does_not_follow_symlinks(env):
    reg, _, _ = env
    out = reg.call("list_files", {"depth": 3})
    assert out.ok and "symlink, not followed" in out.text and "secret.txt" not in out.text


def test_bad_arguments_return_errors(env):
    reg, _, _ = env
    assert "not valid JSON" in reg.call("read_file", "{bad").text
    assert "unknown tool" in reg.call("rm_rf", {}).text
    assert "missing required" in reg.call("read_file", {}).text
    assert "unknown argument" in reg.call("read_file", {"path": "repo/a.py", "foo": 1}).text
    assert reg.call("read_file", {"path": "repo/a.py", "max_lines": "1"}).ok   # "1" coerced to int


def test_every_call_is_logged(env):
    reg, _, run_dir = env
    reg.call("list_files", {})
    reg.logger.close()
    recs = list(read_trace(run_dir / "trace.jsonl"))
    calls = [r for r in recs if r["type"] == "tool_call"]
    results = [r for r in recs if r["type"] == "tool_result"]
    assert len(calls) == len(results) == 1
    assert calls[0]["payload"]["id"] == results[0]["payload"]["id"]


@needs_bwrap
def test_shell_exit_codes(env):
    reg, _, _ = env
    out = reg.call("run_shell", {"command": "echo hi"})
    assert out.ok and "exit_code: 0" in out.text and "hi" in out.text
    out = reg.call("run_shell", {"command": "exit 4"})
    assert not out.ok and "exit_code: 4" in out.text


@needs_bwrap
def test_timeout_is_capped(env):
    reg, _, _ = env
    reg.max_timeout_s = 2
    out = reg.call("run_shell", {"command": "sleep 30", "timeout_s": 100})
    assert "TIMED OUT" in out.text and "capped" in out.text


@needs_bwrap
def test_run_python(env):
    reg, _, _ = env
    out = reg.call("run_python", {"code": "print(2 + 3)"})
    assert out.ok and "5" in out.text


@needs_bwrap
def test_full_output_saved_outside_sandbox(env):
    reg, _, run_dir = env
    reg.model_output_chars = 1000
    out = reg.call("run_shell", {"command": "python3 -c \"print('x' * 50000)\""})
    assert "omitted" in out.text
    saved = list((run_dir / "tool_outputs").glob("*_run_shell.stdout"))
    assert len(saved) == 1 and len(saved[0].read_text()) == 50001
