import json
import subprocess

import pytest

from ssa.agent_loop import Checkpoints
from ssa.cost_meter import CostMeter
from ssa.orchestrator import run_once

VALID_RESULT = {
    "schema_version": "1", "paper_id": "X1",
    "target": {"metric": "score", "paper_value": 4.43, "condition": "model-a", "table_ref": "Table 1"},
    "reproduced": {"metric": "score", "value": 4.40, "command": "python3 s.py", "output_file": "out/r.json"},
    "raw_outputs": ["out/r.json"], "scoring_command": "python3 s.py",
}


def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True,
                          text=True, check=True).stdout.strip()


class FakeKey:
    def usage(self):
        return {"usage": 0.0, "limit": None, "limit_remaining": None, "label": "fake"}


class FakeLLM:
    def __init__(self, script):
        self.script = list(script)

    def chat(self, messages, tools=None, tool_choice=None, phase=None):
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return {"choices": [{"message": step}]}


def write_result_then_stop():
    return FakeLLM([
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {
            "name": "write_file",
            "arguments": json.dumps({"path": ".ssa/result.json", "content": json.dumps(VALID_RESULT)})}}]},
        {"role": "assistant", "content": "Done."},
    ])


@pytest.fixture
def setup(tmp_path):
    cand = tmp_path / "cand"
    repo = cand / "X" / "src"
    repo.mkdir(parents=True)
    (repo / "s.py").write_text("print('hi')\n")
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@t")
    _git(repo, "config", "user.name", "t")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "c1")
    (cand / "X" / "paper").mkdir(parents=True)
    (cand / "X" / "paper" / "p.pdf").write_bytes(b"%PDF-1.4 x")
    target = {"candidate_dir": "X", "paper_dir": "paper", "repo_dir": "src",
              "commit": _git(repo, "rev-parse", "HEAD"), "provide_paper_text": False}
    cfg = {
        "paths": {"candidates_root": str(cand), "work_root": str(tmp_path / "work"),
                  "answer_keys_dir": str(tmp_path / "keys")},
        "targets": {"X1": target},
        "tools": {"model_output_chars": 20000, "read_max_lines": 400,
                  "write_max_bytes": 1_000_000, "list_max_entries": 500},
        "sandbox": {"timeout_s": 60, "mem_mb": 4096, "max_output_chars": 20000, "bwrap_bin": "bwrap"},
        "evaluation": {"tolerance_relative": 0.02, "drifted_relative": 0.04,
                       "fabrication_tolerance_abs": 0.005, "scoring_timeout_s": 60},
        "agent_loop": {"max_steps": 10, "max_tool_calls": 20, "wall_clock_s": 600,
                       "max_agent_cost_usd": 1.0, "long_command_timeout_s": 3600},
        "agent_task": {"env_notes": ["note"]},
        "agent_llm": {"model": "m", "provider": {"order": ["deepinfra"]}, "temperature": 0.0},
        "cost": {"late_recheck_s": 0},
    }
    return cfg, tmp_path


def go(setup, llm, answers, smoke=True):
    cfg, tmp = setup
    meters = []

    def meter_factory(lg):
        m = CostMeter(FakeKey(), FakeKey(), logger=lg, settle_seconds=0, settle_polls=4,
                      sleep=lambda s: None)
        meters.append(m)
        return m

    summary = run_once(
        cfg=cfg, cfg_text="cfg: test", target_id="X1", runs_dir=tmp / "runs", harness_root=tmp,
        secrets=["sk-test-secret"], llm_factory=lambda lg, m: llm, meter_factory=meter_factory,
        sandbox_factory=lambda ws, repro_key=None: None,
        checkpoints_factory=lambda lg, timer: Checkpoints(lg, mode="scripted", answers=answers,
                                                          timer=timer),
        smoke=smoke, sleep=lambda s: None, print_fn=lambda *a, **k: None)
    return summary, meters


def test_full_cycle_smoke(setup):
    s, meters = go(setup, write_result_then_stop(), {"proceed": "yes"})
    assert s["status"] == "finished" and s["excluded_from_baseline"] is True
    assert s["loop"]["stop_reason"] == "completed" and s["loop"]["result_written"]
    assert s["evaluation"]["verdict"]["status"] == "no_target_selected"
    assert s["target_model"] is None
    assert {"elapsed", "elapsed_active", "paused_s", "retry_wait_s"} <= set(s)
    assert "run_late" in meters[0].snapshots and "agent_usd_final" in s["cost"]
    from pathlib import Path
    rd = Path(s["run_dir"])
    for f in ("run_summary.json", "agent_result.json", "task_card.md",
              "config_used.yaml", "workspace_manifest.json", "trace.jsonl"):
        assert (rd / f).is_file(), f
    assert s["tool_timeout_cap_s"] == 60                    # smoke never raises the cap


def test_declined_checkpoint_does_not_start(setup):
    s, meters = go(setup, FakeLLM([]), {"proceed": "no"})
    assert s["status"] == "not_started" and not meters      # no cost snapshot, no LLM call


def test_crash_still_settles_costs_and_writes_summary(setup):
    s, meters = go(setup, FakeLLM([RuntimeError("bug")]), {"proceed": "yes"})
    assert s["status"] == "harness_error" and "bug" in s["loop"]["error"]
    assert "run_end" in meters[0].snapshots


def test_long_commands_only_when_approved(setup):
    s, _ = go(setup, write_result_then_stop(), {"proceed": "yes", "long_commands": "yes"}, smoke=False)
    assert s["tool_timeout_cap_s"] == 3600 and s["excluded_from_baseline"] is False
    s, _ = go(setup, write_result_then_stop(), {"proceed": "yes"}, smoke=False)
    assert s["tool_timeout_cap_s"] == 60                    # default answer is "no"
