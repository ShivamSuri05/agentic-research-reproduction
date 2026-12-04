"""Shared fixtures for the MAS tests: a role-scripted fake LLM, a fake sandbox and a run helper."""
import json
from pathlib import Path

import yaml

from mas.arm import build_arm
from ssa.agent_loop import Checkpoints
from ssa.cost_meter import CostMeter
from ssa.orchestrator import run_once
from ssa.sandbox import ExecResult
from tests.test_batch8 import FakeKey

ROOT = Path(__file__).resolve().parents[1]

PLAN = {
    "target": {"metric": "score", "paper_value": 4.43, "condition": "model-a", "table_ref": "Table 1",
               "source_location": "section 4"},
    "method": {"entrypoints": ["s.py"], "scoring_command": "python3 s.py",
               "how_metric_is_computed": "mean of per-example scores"},
    "steps": [{"id": "1", "title": "run", "details": "run the script"}],
    "expected_raw_outputs": ["out/r.json"], "acceptance_checks": ["file exists"],
    "risks": [], "unknowns": [],
}
REPORT = {
    "status": "done", "summary": "ran it", "commands": [{"command": "python3 s.py", "purpose": "run", "exit_code": 0}],
    "raw_outputs": ["out/r.json"], "scoring_command": "python3 s.py", "measured_value": 4.4,
    "deviations": [], "issues": [],
}
REVIEW_OK = {
    "verdict": "accept", "recomputed_value": 4.4, "claimed_value": 4.4,
    "checks": [{"name": "outputs exist", "passed": True, "evidence": "ls out/r.json"}],
    "executed_settings": "defaults", "findings": [], "required_fixes": [], "result_written": True,
}
REVIEW_REVISE = {**REVIEW_OK, "verdict": "revise", "findings": ["x"], "required_fixes": ["rerun"]}
DISPATCH_CODER = {"to": "coder", "instruction": "run the plan", "reason": "plan ready"}
DISPATCH_EVAL = {"to": "evaluator", "instruction": "verify", "reason": "report ready"}
FINISH_OK = {"outcome": "accepted", "summary": "done"}
SELECT = {"candidates": [{"model": "model-a", "source": "Table 1"}]}


def msg(content="", calls=None):
    m = {"role": "assistant", "content": content}
    if calls:
        m["tool_calls"] = calls
    return m


def call(name, args, cid):
    return {"id": cid, "type": "function",
            "function": {"name": name, "arguments": args if isinstance(args, str) else json.dumps(args)}}


def result_json(**over):
    from tests.test_batch8 import VALID_RESULT
    return json.dumps({**VALID_RESULT, **over})


class FakeSandbox:
    def run(self, command, timeout_s=0):
        return ExecResult(command, 0, "ok\n", "", False, 0.01)


class ScriptedMAS:
    """Replays one queue of assistant messages per role; the role arrives as `phase`."""

    def __init__(self, scripts, meter=None, cost=0.0):
        self.q = {r: list(v) for r, v in scripts.items()}
        self.meter = meter
        self.cost = cost
        self.seen = []            # (role, tool names, copy of messages)

    def chat(self, messages, tools=None, tool_choice=None, phase=None):
        self.seen.append((phase, [s["function"]["name"] for s in tools or []], list(messages)))
        if self.meter is not None:
            self.meter.record_agent_call({"usage": {"cost": self.cost, "prompt_tokens": 100,
                                                    "completion_tokens": 10,
                                                    "prompt_tokens_details": {"cached_tokens": 50}}}, phase)
        queue = self.q.get(phase) or []
        if not queue:
            raise AssertionError(f"no scripted reply left for role {phase}")
        step = queue.pop(0)
        if isinstance(step, Exception):
            raise step
        return {"choices": [{"message": step}]}

    def first_message(self, role):
        return next(m for r, _, m in self.seen if r == role)

    def tools_of(self, role):
        return next(t for r, t, _ in self.seen if r == role)


def happy_scripts():
    return {
        "planner": [msg("", [call("select_target_model", SELECT, "p1")]),
                    msg("", [call("submit_plan", PLAN, "p2")])],
        "orchestrator": [msg("", [call("dispatch", DISPATCH_CODER, "o1")]),
                         msg("", [call("dispatch", DISPATCH_EVAL, "o2")]),
                         msg("", [call("finish", FINISH_OK, "o3")])],
        "coder": [msg("", [call("write_file", {"path": "repo/out/r.json", "content": "{}"}, "c1")]),
                  msg("", [call("submit_work_report", REPORT, "c2")])],
        "evaluator": [msg("", [call("run_shell", {"command": "ls repo/out"}, "e1")]),
                      msg("", [call("write_file", {"path": ".ssa/result.json", "content": result_json()}, "e2")]),
                      msg("", [call("submit_review", REVIEW_OK, "e3")])],
    }


def write_params(tmp_path, **over):
    raw = yaml.safe_load((ROOT / "mas" / "mas_config.yaml").read_text())
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(raw["mas"].get(k), dict):
            raw["mas"][k].update(v)
        else:
            raw["mas"][k] = v
    p = Path(tmp_path) / "mas_params.yaml"
    p.write_text(yaml.safe_dump(raw))
    return p


def go_mas(setup, scripts, answers=None, *, cost=0.0, params=None, smoke=False, llm=None, **kw):
    cfg, tmp = setup
    meters = []
    holder = {}

    def meter_factory(lg):
        m = CostMeter(FakeKey(), FakeKey(), logger=lg, settle_seconds=0, settle_polls=4,
                      sleep=lambda s: None)
        meters.append(m)
        return m

    def llm_factory(lg, m):
        holder["llm"] = llm or ScriptedMAS(scripts, meter=m, cost=cost)
        return holder["llm"]

    summary = run_once(
        cfg=cfg, cfg_text="cfg: test", target_id="X1", runs_dir=tmp / "runs", harness_root=tmp,
        secrets=["sk-test-secret"], llm_factory=llm_factory, meter_factory=meter_factory,
        sandbox_factory=lambda ws, repro_key=None: FakeSandbox(),
        checkpoints_factory=lambda lg, timer: Checkpoints(lg, mode="scripted", timer=timer,
                                                          answers=answers or {"proceed": "yes"}),
        smoke=smoke, arm=build_arm(ROOT, params), target_model_override="model-a",
        sleep=lambda s: None, print_fn=lambda *a, **k: None, **kw)
    return summary, holder["llm"], meters[0]


def trace(summary):
    from ssa.logger import read_trace
    return list(read_trace(Path(summary["run_dir"]) / "trace.jsonl"))


def events(summary, kind):
    return [r["payload"] for r in trace(summary) if r["type"] == kind]
