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


def go(setup, llm, answers, smoke=True, **kw):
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
        smoke=smoke, sleep=lambda s: None, print_fn=lambda *a, **k: None, **kw)
    return summary, meters


def test_full_cycle_smoke(setup):
    s, meters = go(setup, write_result_then_stop(), {"proceed": "yes"})
    assert s["status"] == "finished" and s["excluded_from_baseline"] is True
    assert s["loop"]["stop_reason"] == "completed" and s["loop"]["result_written"]
    assert s["evaluation"]["verdict"]["status"] == "no_target_selected"
    assert s["evaluation"]["verdict"]["paper_id"] == "X1"      # paper ID, not the paper name
    assert s["target_model"] is None
    assert {"elapsed", "elapsed_active", "paused_s", "retry_wait_s"} <= set(s)
    assert s["retry_wait"] == {"agent_llm_s": 0.0, "key_usage_s": 0.0}
    assert "retry_wait_s" not in s["cost"]["summary"]
    assert s["cost"]["summary"]["key_usage_retry_wait_s"] == 0.0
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


class RecordingLLM(FakeLLM):
    def chat(self, messages, tools=None, tool_choice=None, phase=None):
        self.messages = list(messages)
        return super().chat(messages, tools, tool_choice, phase)


def _call(cid, name, args):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


@pytest.fixture
def subset_setup(setup, monkeypatch):
    """Target with a labelled per-condition key, a subset block and a pinned reference file."""
    import ssa.evaluator as evaluator

    cfg, tmp = setup
    repo = tmp / "cand" / "X" / "src"
    ref = [{"question": f"q{i}", "answers": [f"a{i}"], "ctxs": [i]} for i in range(20)]
    (repo / "data.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ref))
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "data")
    key = {"paper_id": "X1", "metric": "accuracy", "paper_value": 50.0,
           "condition": "Table 2, Index 1", "reported_value": "50.0%",
           "target": {"table_ref": "Table 2", "accepted_condition_keywords": ["table 2"]},
           "predictions": {"reference": "data.jsonl", "take_fields": ["model_answer"],
                           "match_fields": ["ctxs"]},
           "scoring": {"command": "score {predictions}",
                       "parse": {"mode": "regex", "pattern": r"x ([0-9.]+)", "scale": 100}},
           "ci": "binomial"}
    cfg["targets"]["X1"].update(
        commit=_git(repo, "rev-parse", "HEAD"),
        model_aliases={"Model A (16K)": ["model-a-16k"]},
        subset={"n_examples": 20, "seed": 7},
        answer_keys={"Model A (16K)": [{**key, "condition": "Table 2, Index 0", "paper_value": 90.0}, key]})
    cfg["evaluation"]["min_coverage"] = 1.0

    scored = {}

    def fake_rescore(**kw):        # stands in for the sandboxed repo scorer
        rows = [json.loads(line) for line in kw["extra_files"][".ssa_eval/predictions.jsonl"].splitlines()]
        scored["rows"] = rows
        return 100 * sum(r["model_answer"] in r["answers"] for r in rows) / len(rows), "", ""

    monkeypatch.setattr(evaluator, "_rescore", fake_rescore)
    return scored


def _subset_agent(n_answered):
    from ssa.target_spec import sample_indices

    idx = sample_indices(20, 50, 7)
    rows = [{"question": f"q{i}", "answers": ["tampered"], "ctxs": [i],
             "model_answer": f"a{i}" if pos < 5 else "tampered"}
            for pos, i in enumerate(idx[:n_answered])] + [{"question": "q-extra", "model_answer": "x"}]
    # same questions, another condition (different documents), listed first: must not be scored
    other = [{"question": f"q{i}", "ctxs": ["other"], "model_answer": f"a{i}"} for i in idx]
    result = {**VALID_RESULT, "target": {"metric": "accuracy", "paper_value": 50.0,
                                         "condition": "model-a-16k, Table 2 Index 1", "table_ref": "Table 2"},
              "reproduced": {**VALID_RESULT["reproduced"], "value": 0.5},
              "raw_outputs": ["out/other.jsonl", "out/preds.jsonl"]}
    return RecordingLLM([
        _call("c1", "select_target_model", {"candidates": [{"model": "model-a-16k", "source": "Table 2"}]}),
        _call("c2", "write_file", {"path": "repo/out/preds.jsonl",
                                   "content": "".join(json.dumps(r) + "\n" for r in rows)}),
        _call("c3", "write_file", {"path": "repo/out/other.jsonl",
                                   "content": "".join(json.dumps(r) + "\n" for r in other)}),
        _call("c4", "write_file", {"path": ".ssa/result.json", "content": json.dumps(result)}),
        {"role": "assistant", "content": "Done."},
    ]), idx


def test_condition_and_subset_reach_agent_and_verdict(setup, subset_setup):
    llm, idx = _subset_agent(n_answered=10)
    s, _ = go(setup, llm, {"proceed": "yes"}, target_model_override="model-a-16k",
              target_condition_override="2", subset_percent_override=50)
    from pathlib import Path
    from ssa.target_spec import load_subset_indices

    tool_text = next(m["content"] for m in llm.messages if m["role"] == "tool")
    assert "Target result: Table 2, Index 1, reported 50.0%." in tool_text
    assert "random subset of 10 of 20 examples (50%, seed 7)" in tool_text
    assert s["target_condition"]["label"] == "Table 2, Index 1"
    assert s["scope"]["n_selected"] == 10 and s["scope"]["seed"] == 7
    assert load_subset_indices(s["run_dir"]) == idx
    ws_subset = json.loads((Path(s["workspace"]) / ".ssa" / "subset.json").read_text())
    assert ws_subset["indices"] == idx

    v = s["evaluation"]["verdict"]
    assert v["status"] == "reproduced" and v["paper_value"] == 50.0       # key chosen by condition
    assert v["n_scored"] == 10 and v["coverage"] == 1.0
    assert v["recomputed_value"] == pytest.approx(50.0)
    assert v["target_correct"] is True and v["claim_mismatch"] is False   # 0.5 claim, 50 % score
    assert v["ci"]["paper_in_ci"] is True
    assert v["condition_check"]["rows_other_condition"] == 10
    assert v["condition_check"]["files_used"] == ["out/preds.jsonl"]
    assert any("outside the selected examples" in n for n in v["notes"])
    assert all(r["answers"] != ["tampered"] for r in subset_setup["rows"])   # gold from the pinned file


def test_missing_subset_outputs_are_incomplete(setup, subset_setup):
    llm, _ = _subset_agent(n_answered=7)
    s, _ = go(setup, llm, {"proceed": "yes"}, target_model_override="Model A (16K)",
              target_condition_override="Table 2, Index 1", subset_percent_override=50)
    v = s["evaluation"]["verdict"]
    assert v["status"] == "incomplete_outputs" and v["coverage"] == pytest.approx(0.7)
    assert v["recomputed_value"] is not None                             # partial score kept for RQ4
