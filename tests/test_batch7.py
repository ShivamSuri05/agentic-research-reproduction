import json

import pytest

from ssa.agent_loop import Checkpoints, LoopLimits, require_proceed, run_agent
from ssa.cost_meter import CostMeter
from ssa.llm_client import LLMError
from ssa.logger import TraceLogger, read_trace
from ssa.prompts import SYSTEM_PROMPT, build_task_card
from ssa.result_contract import validate_result
from ssa.tools import ToolRegistry

VALID_RESULT = {
    "schema_version": "1", "paper_id": "X1",
    "target": {"metric": "score", "paper_value": 4.43, "condition": "model-a", "table_ref": "Table 1"},
    "reproduced": {"metric": "score", "value": 4.40, "command": "python3 s.py", "output_file": "out/r.json"},
    "raw_outputs": ["out/r.json"], "scoring_command": "python3 s.py",
}


class FakeLLM:
    """Replays scripted assistant messages; records cost through the meter if given."""

    def __init__(self, script, meter=None, cost=0.0):
        self.script = list(script)
        self.meter = meter
        self.cost = cost

    def chat(self, messages, tools=None, tool_choice=None, phase=None):
        if self.meter is not None:
            self.meter.record_agent_call({"usage": {"cost": self.cost}}, phase or "agent")
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return {"choices": [{"message": step}]}


def msg(content="", calls=None):
    m = {"role": "assistant", "content": content}
    if calls:
        m["tool_calls"] = calls
    return m


def call(name, args, cid):
    arguments = args if isinstance(args, str) else json.dumps(args)
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": arguments}}


class FakeKey:
    def __init__(self, values):
        self.values = list(values)
        self.i = 0

    def usage(self):
        v = self.values[min(self.i, len(self.values) - 1)]
        self.i += 1
        return {"usage": v, "limit": None, "limit_remaining": None, "label": "fake"}


@pytest.fixture
def env(tmp_path):
    ws = tmp_path / "ws"
    (ws / "repo").mkdir(parents=True)
    (ws / "paper").mkdir()
    (ws / "paper" / "paper.txt").write_text("text")
    lg = TraceLogger(tmp_path / "run", "t")
    reg = ToolRegistry(ws, None, lg, output_dir=tmp_path / "run" / "out")
    yield reg, lg, ws, tmp_path
    lg.close()


def test_completes_after_writing_result(env):
    reg, lg, ws, _ = env
    llm = FakeLLM([
        msg("", [call("write_file", {"path": ".ssa/result.json", "content": json.dumps(VALID_RESULT)}, "c1")]),
        msg("Done."),
    ])
    out = run_agent(llm=llm, tools=reg, logger=lg, task_card="task", limits=LoopLimits())
    assert out.stop_reason == "completed" and out.result_written
    assert out.steps == 2 and out.tool_calls == 1 and out.final_text == "Done."
    assert validate_result(json.loads((ws / ".ssa" / "result.json").read_text())) == []


def test_max_steps(env):
    reg, lg, _, _ = env
    llm = FakeLLM([msg("", [call("list_files", {}, "c1")]),
                   msg("", [call("list_files", {}, "c2")])])
    out = run_agent(llm=llm, tools=reg, logger=lg, task_card="t", limits=LoopLimits(max_steps=2))
    assert out.stop_reason == "max_steps" and out.steps == 2 and not out.result_written


def test_max_tool_calls_stops_mid_batch(env):
    reg, lg, _, _ = env
    llm = FakeLLM([msg("", [call("list_files", {}, "c1"), call("list_files", {}, "c2")])])
    out = run_agent(llm=llm, tools=reg, logger=lg, task_card="t", limits=LoopLimits(max_tool_calls=1))
    assert out.stop_reason == "max_tool_calls" and out.tool_calls == 1


def test_cost_limit(env):
    reg, lg, _, _ = env
    meter = CostMeter(None, None, logger=lg)
    llm = FakeLLM([msg("", [call("list_files", {}, "c")])] * 5, meter=meter, cost=0.6)
    out = run_agent(llm=llm, tools=reg, logger=lg, task_card="t",
                    limits=LoopLimits(max_agent_cost_usd=1.0), meter=meter)
    assert out.stop_reason == "cost_limit" and out.steps == 2


def test_llm_error_stops_run(env):
    reg, lg, _, _ = env
    out = run_agent(llm=FakeLLM([LLMError("boom")]), tools=reg, logger=lg, task_card="t",
                    limits=LoopLimits())
    assert out.stop_reason == "llm_error" and "boom" in out.error


def test_bad_arguments_reach_model_and_loop_continues(env):
    reg, lg, _, tmp = env
    llm = FakeLLM([msg("", [call("read_file", "{bad", "c1")]), msg("Gave up on that file.")])
    out = run_agent(llm=llm, tools=reg, logger=lg, task_card="t", limits=LoopLimits())
    assert out.stop_reason == "completed" and out.tool_calls == 1
    lg.close()
    results = [r for r in read_trace(tmp / "run" / "trace.jsonl") if r["type"] == "tool_result"]
    assert results[0]["payload"]["ok"] is False


def test_scripted_checkpoint_is_logged(env):
    _, lg, _, tmp = env
    cp = Checkpoints(lg, mode="scripted", answers={"proceed": "yes"})
    require_proceed(cp)
    lg.close()
    cps = [r for r in read_trace(tmp / "run" / "trace.jsonl") if r["type"] == "checkpoint"]
    assert cps[0]["payload"]["source"] == "scripted" and cps[0]["payload"]["answer"] == "yes"


def test_unconfirmed_checkpoint_blocks_run(env):
    _, lg, _, _ = env
    with pytest.raises(RuntimeError):
        require_proceed(Checkpoints(lg, mode="scripted", answers={"proceed": "no"}))
    with pytest.raises(RuntimeError):                  # empty/default answer is "no"
        require_proceed(Checkpoints(lg, mode="scripted", answers={}))


def test_prompts_are_paper_neutral():
    assert "MythoMax" not in SYSTEM_PROMPT and "4.43" not in SYSTEM_PROMPT
    card = build_task_card(paper_id="N27", paper_pdf="Rules.pdf", env_notes=["env note"],
                           max_steps=60, wall_clock_min=120)
    assert "/workspace/paper/Rules.pdf" in card and ".ssa/result.json" in card
    assert "MythoMax" not in card


def test_finalize_waits_for_agent_spend(env):
    _, lg, _, _ = env
    sleeps = []
    meter = CostMeter(FakeKey([0.0, 0.0, 0.5]), FakeKey([0.0]), logger=lg,
                      settle_seconds=30, settle_polls=6, sleep=sleeps.append)
    meter.snapshot("run_start", settle=False)
    meter.record_agent_call({"usage": {"cost": 0.5}}, "agent")
    snap = meter.finalize("run_start", "run_end")
    assert snap["agent"]["usage"] == pytest.approx(0.5)
    d = meter.delta("run_start", "run_end")
    assert d["agent_usd"] == pytest.approx(0.5) and d["settled"] is True
    assert sleeps                                   # it actually waited for the key to update
