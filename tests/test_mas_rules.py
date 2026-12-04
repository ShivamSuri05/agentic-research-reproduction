import json
from pathlib import Path

import pytest

from tests.mas_helpers import (DISPATCH_CODER, DISPATCH_EVAL, FINISH_OK, PLAN, REPORT, REVIEW_OK, SELECT,
                               call, events, go_mas, happy_scripts, msg, result_json, write_params)
from tests.test_batch8 import setup  # noqa: F401  (fixture)
from tests.test_mas_flow import guards, limits, roomy  # noqa: F401  (fixtures/helpers)


def test_review_must_come_with_a_result_written_in_the_same_turn(roomy):
    s = happy_scripts()
    # first evaluator turn writes a result and revises; second turn does not rewrite it and accepts
    s["orchestrator"] = [msg("", [call("dispatch", DISPATCH_CODER, "o1")]),
                         msg("", [call("dispatch", DISPATCH_EVAL, "o2")]),
                         msg("", [call("dispatch", DISPATCH_CODER, "o3")]),
                         msg("", [call("dispatch", DISPATCH_EVAL, "o4")]),
                         msg("", [call("finish", FINISH_OK, "o5")])]
    revise = {**REVIEW_OK, "verdict": "revise", "required_fixes": ["x"]}
    s["evaluator"] = [msg("", [call("run_shell", {"command": "ls"}, "e1")]),
                      msg("", [call("write_file", {"path": ".ssa/result.json", "content": result_json()}, "e2")]),
                      msg("", [call("submit_review", revise, "e3")]),
                      msg("", [call("run_shell", {"command": "ls"}, "e4")]),
                      msg("", [call("submit_review", REVIEW_OK, "e5")]),          # stale: not rewritten
                      msg("", [call("write_file", {"path": ".ssa/result.json",
                                                   "content": result_json(scoring_command="python3 s2.py")}, "e6")]),
                      msg("", [call("submit_review", REVIEW_OK, "e7")])]
    s["coder"] = s["coder"] + [msg("", [call("submit_work_report", REPORT, "c3")])]
    summary, _, _ = go_mas(roomy, s, params=write_params(roomy[1], turn_caps={"evaluator": 6}))
    assert guards(summary) == ["stale_result"] and summary["mas"]["finish"]["outcome"] == "accepted"


def test_accept_needs_recomputed_value_checks_and_result_written_flag(roomy):
    s = happy_scripts()
    bad = {**REVIEW_OK, "recomputed_value": None, "checks": [], "result_written": False}
    s["evaluator"].insert(2, msg("", [call("submit_review", bad, "e2b")]))
    summary, _, _ = go_mas(roomy, s)
    assert guards(summary) == ["accept_without_evidence"]
    assert summary["mas"]["finish"]["outcome"] == "accepted"


def test_synthetic_coder_report_keeps_the_commands_it_ran(roomy):
    s = happy_scripts()
    s["coder"] = [msg("", [call("run_shell", {"command": "echo one"}, "c1")]), msg("done"), msg("done"), msg("done")]
    s["orchestrator"] = s["orchestrator"][:2] + [msg("", [call("finish", FINISH_OK, "o3")])]
    summary, _, _ = go_mas(roomy, s)
    report = next(m for m in events(summary, "mas_message") if m["type"] == "work_report")
    assert report["synthetic"] and report["body"]["commands"][0]["command"] == "echo one"
    assert report["body"]["commands"][0]["exit_code"] == 0


def test_replan_supersedes_the_old_report_so_coding_can_resume(roomy):
    s = happy_scripts()
    blocked = {**REPORT, "status": "blocked", "raw_outputs": []}
    s["coder"] = [msg("", [call("submit_work_report", blocked, "c1")]),
                  msg("", [call("submit_work_report", REPORT, "c2")])]
    s["planner"] = s["planner"] + [msg("", [call("submit_plan", PLAN, "p3")])]
    s["orchestrator"] = [msg("", [call("dispatch", DISPATCH_CODER, "o1")]),
                         msg("", [call("dispatch", {"to": "planner", "instruction": "replan", "reason": "blocked"}, "o2")]),
                         msg("", [call("dispatch", DISPATCH_CODER, "o3")]),
                         msg("", [call("dispatch", DISPATCH_EVAL, "o4")]),
                         msg("", [call("finish", FINISH_OK, "o5")])]
    summary, _, _ = go_mas(roomy, s)
    assert guards(summary) == [] and summary["mas"]["coordination"]["replans"] == 1
    assert summary["mas"]["finish"]["outcome"] == "accepted"


def test_orchestrator_receives_the_checkpoint_text_too(roomy):
    summary, llm, _ = go_mas(roomy, happy_scripts())
    sel = next(m["content"] for r, _, mm in llm.seen if r == "planner" for m in mm if m["role"] == "tool")
    assert sel in llm.first_message("orchestrator")[1]["content"]


def test_handoff_calls_are_traced_and_linked_to_their_messages(roomy):
    from tests.mas_helpers import trace
    summary, _, _ = go_mas(roomy, happy_scripts())
    calls = [r["payload"] for r in trace(summary) if r["type"] == "tool_call" and r["payload"].get("handoff")]
    results = [r["payload"] for r in trace(summary) if r["type"] == "tool_result" and r["payload"].get("handoff")]
    assert len(calls) == 6 == len(results)
    msg_calls = {m["call_id"] for m in events(summary, "mas_message")}
    assert {c["id"] for c in calls} == msg_calls
    assert all(c["role"] for c in calls) and all(r["ok"] for r in results)
