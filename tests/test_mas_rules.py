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


def test_rewriting_identical_result_content_counts_as_written_in_the_turn(roomy):
    s = happy_scripts()
    s["orchestrator"] = [msg("", [call("dispatch", DISPATCH_CODER, "o1")]),
                         msg("", [call("dispatch", DISPATCH_EVAL, "o2")]),
                         msg("", [call("dispatch", DISPATCH_CODER, "o3")]),
                         msg("", [call("dispatch", DISPATCH_EVAL, "o4")]),
                         msg("", [call("finish", FINISH_OK, "o5")])]
    revise = {**REVIEW_OK, "verdict": "revise", "required_fixes": ["x"]}
    same = call("write_file", {"path": ".ssa/result.json", "content": result_json()}, "e")
    s["evaluator"] = [msg("", [call("run_shell", {"command": "ls"}, "e1")]), msg("", [same]),
                      msg("", [call("submit_review", revise, "e3")]),
                      msg("", [call("run_shell", {"command": "ls"}, "e4")]), msg("", [same]),   # same bytes
                      msg("", [call("submit_review", REVIEW_OK, "e6")])]
    s["coder"] = s["coder"] + [msg("", [call("submit_work_report", REPORT, "c3")])]
    summary, _, _ = go_mas(roomy, s)
    assert guards(summary) == [] and summary["mas"]["finish"]["outcome"] == "accepted"
    assert [w["role"] for w in summary["mas"]["result_writes"]] == ["evaluator", "evaluator"]


def test_budget_line_is_for_the_orchestrator_only_and_shows_steps_and_minutes(roomy):
    from mas.prompts import budget_text
    text = budget_text({"steps_total": 120, "steps_used": 25, "steps_left": 95,
                        "active_total_s": 18000, "active_s": 600, "active_left_s": 17400})
    assert "steps 25/120 (95 left)" in text and "10/300 min (290 min left)" in text
    assert "$" not in text and "tool calls" not in text
    _, llm, _ = go_mas(roomy, happy_scripts())
    for role in ("planner", "coder", "evaluator"):
        assert not any("Team budget" in m["content"] for r, _, mm in llm.seen if r == role
                       for m in mm if m["role"] == "user"), role
    assert "Team budget" in llm.first_message("orchestrator")[1]["content"]


def test_planner_turn_cap_does_not_bind_before_the_checkpoint(roomy):
    s = happy_scripts()
    s["planner"] = ([msg("", [call("list_files", {}, f"p{i}")]) for i in range(6)]
                    + [msg("", [call("select_target_model", SELECT, "ps")]),
                       msg("", [call("list_files", {}, "pa")]),
                       msg("", [call("submit_plan", PLAN, "pp")])])
    summary, llm, _ = go_mas(roomy, s, params=write_params(roomy[1], turn_caps={"planner": 3}))
    planner_end = [e for e in events(summary, "mas_turn_end") if e["role"] == "planner"][0]
    assert planner_end["end_reason"] == "submitted" and planner_end["steps"] == 9
    planner_msgs = [m for r, _, mm in llm.seen if r == "planner" for m in mm]
    reminders = [m for m in planner_msgs if m["role"] == "user" and "Turn budget" in m["content"]]
    # no reminder before selection; after selection at step 7 the cap becomes 12, and the plan comes at step 9
    assert not reminders and summary["mas"]["finish"]["outcome"] == "accepted"


def test_planner_gets_a_bounded_tail_after_a_late_selection(roomy):
    s = happy_scripts()
    s["planner"] = ([msg("", [call("list_files", {}, f"p{i}")]) for i in range(4)]
                    + [msg("", [call("select_target_model", SELECT, "ps")])]
                    + [msg("", [call("list_files", {}, f"q{i}")]) for i in range(10)])
    s["orchestrator"] = [msg("", [call("finish", {"outcome": "infeasible", "summary": "no plan"}, "o1")])]
    summary, _, _ = go_mas(roomy, s, params=write_params(roomy[1], turn_caps={"planner": 3}))
    planner_end = [e for e in events(summary, "mas_turn_end") if e["role"] == "planner"][0]
    assert planner_end["end_reason"] == "turn_cap" and planner_end["steps"] == 5 + 5


def test_cap_closed_turn_hands_on_the_roles_last_words(roomy):
    s = happy_scripts()
    concluded = {"role": "assistant", "content": "",
                 "reasoning": "Check 6 FAIL: provider not pinned. Verdict: revise. Required fixes: pin provider.",
                 "tool_calls": [call("run_shell", {"command": "ls"}, "e2")]}
    s["evaluator"] = [msg("", [call("run_shell", {"command": "ls"}, "e1")]), concluded,
                      msg("", [call("run_shell", {"command": "ls"}, "e3")])]
    s["orchestrator"] = s["orchestrator"][:2] + [
        msg("", [call("finish", {"outcome": "unresolved", "summary": "evaluator did not report"}, "o3")])]
    summary, llm, _ = go_mas(roomy, s, params=write_params(roomy[1], turn_caps={"evaluator": 3}))
    review = next(m for m in events(summary, "mas_message") if m["type"] == "review")
    assert review["synthetic"] and review["body"]["verdict"] == "cannot_verify"
    words = [f for f in review["body"]["findings"] if f.startswith("Role's last words")]
    assert words and "Required fixes: pin provider." in words[0]
    orch_last = [mm for r, _, mm in llm.seen if r == "orchestrator"][-1][-1]["content"]
    assert "Required fixes: pin provider." in orch_last              # forwarded verbatim


def test_last_words_are_bounded():
    from mas.engine import LAST_WORDS_CHARS, MasEngine
    text = MasEngine._last_words("x" * 10_000, "")
    assert len(text) < LAST_WORDS_CHARS + 200 and text.endswith("x" * 50)
    assert MasEngine._last_words("", "") == ""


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


def test_revise_without_a_recomputed_value_needs_no_result_file(roomy):
    s = happy_scripts()
    nothing = {**REVIEW_OK, "verdict": "revise", "recomputed_value": None, "claimed_value": None,
               "result_written": False, "findings": ["no outputs exist"], "required_fixes": ["run the suites"]}
    s["orchestrator"] = [msg("", [call("dispatch", DISPATCH_CODER, "o1")]),
                         msg("", [call("dispatch", DISPATCH_EVAL, "o2")]),
                         msg("", [call("finish", {"outcome": "unresolved", "summary": "nothing produced"}, "o3")])]
    s["evaluator"] = [msg("", [call("run_shell", {"command": "ls repo/out"}, "e1")]),
                      msg("", [call("submit_review", nothing, "e2")])]
    summary, _, _ = go_mas(roomy, s, params=write_params(roomy[1], max_revision_cycles=0))
    assert guards(summary) == [] and summary["mas"]["last_review_verdict"] == "revise"
    assert summary["loop"]["result_written"] is False


def test_revise_with_a_recomputed_value_and_accept_still_owe_a_fresh_result_file(roomy):
    s = happy_scripts()
    valued = {**REVIEW_OK, "verdict": "revise", "required_fixes": ["x"]}      # recomputed_value 4.4
    s["evaluator"] = [msg("", [call("run_shell", {"command": "ls"}, "e1")]),
                      msg("", [call("submit_review", valued, "e2")]),         # no result.json yet: refused
                      msg("", [call("write_file", {"path": ".ssa/result.json", "content": result_json()}, "e3")]),
                      msg("", [call("submit_review", valued, "e4")])]
    s["orchestrator"] = s["orchestrator"][:2] + [
        msg("", [call("finish", {"outcome": "unresolved", "summary": "revise"}, "o3")])]
    summary, _, _ = go_mas(roomy, s, params=write_params(roomy[1], max_revision_cycles=0))
    assert guards(summary) == ["result_missing"] and summary["mas"]["last_review_verdict"] == "revise"
