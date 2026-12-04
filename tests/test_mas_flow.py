import json
from pathlib import Path

import pytest

from mas.messages import Message, render
from ssa.orchestrator import run_once  # noqa: F401  (imported for fixture parity)
from tests.mas_helpers import (DISPATCH_CODER, DISPATCH_EVAL, FINISH_OK, PLAN, REPORT, REVIEW_OK,
                               REVIEW_REVISE, SELECT, ScriptedMAS, call, events, go_mas, happy_scripts,
                               msg, result_json, trace, write_params)
from tests.test_batch8 import setup  # noqa: F401  (fixture)

ROLES = ("planner", "coder", "evaluator", "orchestrator")


@pytest.fixture
def roomy(setup):
    cfg, tmp = setup
    cfg["agent_loop"].update(max_steps=120, max_tool_calls=200, wall_clock_s=18000, max_agent_cost_usd=10.0)
    return setup


def limits(setup, **over):
    cfg, _ = setup
    cfg["agent_loop"].update(max_steps=120, max_tool_calls=200, wall_clock_s=18000, max_agent_cost_usd=10.0)
    cfg["agent_loop"].update(over)


def guards(summary):
    return [g["rule"] for g in events(summary, "mas_guard")]


# ---------------------------------------------------------------- happy path and accounting
def test_happy_path_end_to_end(roomy):
    s, llm, meter = go_mas(roomy, happy_scripts(), cost=0.01)
    assert s["system"] == "multi_agent" and "_mas_" in s["run_id"] and s["excluded_from_baseline"] is False
    assert s["status"] == "finished" and s["loop"]["stop_reason"] == "completed"
    assert s["loop"]["result_written"] is True and s["loop"]["steps"] == 10
    assert s["loop"]["tool_calls"] == 4                        # select_target_model, write, run_shell, write; hand-offs excluded
    assert s["evaluation"]["status"] == "done"                 # the unchanged evaluator ran
    mas = s["mas"]
    assert mas["finish"]["outcome"] == "accepted" and mas["result_writer"] == "evaluator"
    assert mas["select_target_model_calls"] == 1 and mas["result_valid"] is True
    assert mas["coordination"]["handoff_calls"] == 6           # submit_plan, 3 dispatch/finish, report, review
    assert mas["coordination"]["messages_by_type"] == {
        "plan": 1, "dispatch": 2, "work_report": 1, "review": 1, "finish": 1}
    assert [m["id"] for m in events(s, "mas_message")] == ["m001", "m002", "m003", "m004", "m005", "m006"]
    # one target checkpoint only, exactly as in the single-agent run
    assert [c["name"] for c in events(s, "checkpoint")].count("target_model") == 1
    assert Path(s["run_dir"], "mas_config_used.yaml").is_file()
    ws_msgs = sorted(p.name for p in Path(s["workspace"], ".ssa", "mas", "messages").iterdir())
    assert ws_msgs[0].startswith("001_planner_to_orchestrator_plan")


def test_per_role_usage_sums_to_meter_totals(roomy):
    s, _, meter = go_mas(roomy, happy_scripts(), cost=0.01)
    roles = s["mas"]["roles"]
    assert sum(r["cost_usd"] for r in roles.values()) == pytest.approx(meter.agent_cost_from_calls())
    assert sum(r["calls"] for r in roles.values()) == meter.agent_tokens()["calls"] == s["loop"]["steps"]
    assert sum(r["prompt_tokens"] for r in roles.values()) == meter.agent_tokens()["prompt"]
    assert sum(r["cached_tokens"] for r in roles.values()) == meter.agent_tokens()["cached"]
    assert sum(r["steps"] for r in roles.values()) == s["loop"]["steps"]
    assert abs(sum(s["mas"]["coordination"]["step_share_by_role"].values()) - 1) < 1e-3
    assert {c["phase"] for c in events(s, "agent_llm_usage")} == set(ROLES)


def test_every_trace_record_is_attributed_to_a_role(roomy):
    s, _, _ = go_mas(roomy, happy_scripts())
    llm_records = [r for r in trace(s) if r["type"] in ("llm_request", "tool_call", "tool_result", "agent_step")]
    # the fake LLM does not log llm_request; tool and step records must carry the active role as phase
    assert llm_records and all(r["phase"] in ROLES for r in llm_records)
    steps = events(s, "agent_step")
    assert [p["role"] for p in steps][:2] == ["planner", "planner"] and all("turn" in p for p in steps)
    ends = events(s, "mas_turn_end")
    assert [e["role"] for e in ends] == ["planner", "orchestrator", "coder", "orchestrator", "evaluator", "orchestrator"]
    assert all(e["end_reason"] == "submitted" for e in ends)


def test_sa_trace_event_types_are_a_subset_of_mas(roomy, setup):
    from ssa.logger import read_trace
    from tests.test_batch8 import go, write_result_then_stop

    sa, _ = go(setup, write_result_then_stop(), {"proceed": "yes"}, smoke=True)
    sa_types = {r["type"] for r in read_trace(Path(sa["run_dir"]) / "trace.jsonl")}
    ma, _, _ = go_mas(roomy, happy_scripts())
    assert sa_types - {"agent_llm_usage"} <= {r["type"] for r in trace(ma)}


# ---------------------------------------------------------------- tools per role, checkpoint
def test_tool_visibility_per_role(roomy):
    _, llm, _ = go_mas(roomy, happy_scripts())
    assert "select_target_model" in llm.tools_of("planner") and "submit_plan" in llm.tools_of("planner")
    for role in ("coder", "evaluator", "orchestrator"):
        assert "select_target_model" not in llm.tools_of(role)
    assert set(llm.tools_of("orchestrator")) == {"dispatch", "finish"}
    assert "edit_file" in llm.tools_of("coder") and "edit_file" not in llm.tools_of("evaluator")
    assert "run_python" not in llm.tools_of("planner")
    # the checkpoint tool is withdrawn once the target is selected (second planner step)
    second = [t for r, t, m in llm.seen if r == "planner"][1]
    assert "select_target_model" not in second


def test_submit_plan_requires_selected_target_and_valid_schema(roomy):
    scripts = happy_scripts()
    scripts["planner"] = [msg("", [call("submit_plan", PLAN, "p0")]),
                          msg("", [call("select_target_model", SELECT, "p1")]),
                          msg("", [call("submit_plan", {"target": {}}, "p2")]),
                          msg("", [call("submit_plan", PLAN, "p3")])]
    s, _, _ = go_mas(roomy, scripts)
    assert s["mas"]["finish"]["outcome"] == "accepted"
    assert guards(s)[:2] == ["submit_before_selection", "schema_invalid"]
    assert s["mas"]["select_target_model_calls"] == 1


def test_target_brief_and_task_card_reach_every_working_role_verbatim(roomy):
    s, llm, _ = go_mas(roomy, happy_scripts())
    card = (Path(s["run_dir"]) / "task_card.md").read_text()
    assert s["task_card_sha256"]
    for role in ROLES:
        assert card in llm.first_message(role)[1]["content"], role
    sel = next(m["content"] for r, _, mm in llm.seen if r == "planner" for m in mm if m["role"] == "tool")
    assert "CLI selected: model-a" in sel
    for role in ("coder", "evaluator"):
        assert sel in llm.first_message(role)[1]["content"], role
        assert "Target brief" in llm.first_message(role)[1]["content"]


def test_messages_are_forwarded_verbatim(roomy):
    s, llm, _ = go_mas(roomy, happy_scripts())
    plan_msg = next(m for m in events(s, "mas_message") if m["type"] == "plan")
    expected = render(Message(plan_msg["id"], "planner", "orchestrator", "plan", plan_msg["turn"],
                              plan_msg["step"], plan_msg["refs"], False, plan_msg["body"]))
    assert expected in llm.first_message("coder")[1]["content"]
    assert expected in llm.first_message("evaluator")[1]["content"]
    assert expected in llm.first_message("orchestrator")[1]["content"]
    report = next(m for m in events(s, "mas_message") if m["type"] == "work_report")
    assert report["refs"] == ["m001"]
    assert json.dumps(report["body"], indent=2) in llm.first_message("evaluator")[1]["content"]


# ---------------------------------------------------------------- legality
def test_illegal_handoffs_are_refused_and_logged(roomy):
    scripts = happy_scripts()
    scripts["orchestrator"] = [
        msg("", [call("dispatch", DISPATCH_EVAL, "o0")]),            # no report yet
        msg("", [call("finish", FINISH_OK, "o0b")]),                 # not accepted
        msg("", [call("dispatch", DISPATCH_CODER, "o1")]),
        msg("", [call("dispatch", DISPATCH_CODER, "o1b")]),          # report not reviewed yet
        msg("", [call("dispatch", DISPATCH_EVAL, "o2")]),
        msg("", [call("finish", FINISH_OK, "o3")]),
    ]
    # each refusal consumes one orchestrator step in the same turn; allow enough steps
    s, _, _ = go_mas(roomy, scripts, params=write_params(roomy[1], turn_caps={"orchestrator": 4}))
    assert s["mas"]["finish"]["outcome"] == "accepted"
    assert guards(s).count("illegal_dispatch") == 2           # evaluator without a report, coder with an unreviewed one
    assert guards(s).count("finish_refused") == 1


def test_orchestrator_plain_text_is_a_finish_and_obeys_the_same_rules(roomy):
    scripts = happy_scripts()
    scripts["orchestrator"][2] = msg("Everything is verified.")        # plain text after the accept
    s, _, _ = go_mas(roomy, scripts)
    assert s["mas"]["finish"]["outcome"] == "accepted" and s["loop"]["final_text"] == "Everything is verified."


def test_replan_is_illegal_without_a_missing_plan_or_blocked_work(roomy):
    scripts = happy_scripts()
    scripts["orchestrator"].insert(0, msg("", [call("dispatch", {"to": "planner", "instruction": "again",
                                                                  "reason": "r"}, "o0")]))
    s, _, _ = go_mas(roomy, scripts)
    assert guards(s) == ["illegal_dispatch"] and s["mas"]["finish"]["outcome"] == "accepted"


def test_finish_unresolved_needs_attempted_and_verified_work(roomy):
    scripts = happy_scripts()
    unresolved = {"outcome": "unresolved", "summary": "give up"}
    scripts["orchestrator"] = [msg("", [call("finish", unresolved, "o0")]),              # nothing attempted
                               msg("", [call("dispatch", DISPATCH_CODER, "o1")]),
                               msg("", [call("finish", unresolved, "o2")]),              # unreviewed report
                               msg("", [call("dispatch", DISPATCH_EVAL, "o3")]),
                               msg("", [call("finish", unresolved, "o4")])]
    scripts["evaluator"][2] = msg("", [call("submit_review", REVIEW_REVISE, "e3")])
    s, _, _ = go_mas(roomy, scripts, params=write_params(roomy[1], turn_caps={"orchestrator": 4}))
    assert s["mas"]["finish"]["outcome"] == "unresolved" and s["mas"]["finish"]["forced"] is None
    assert guards(s).count("finish_refused") == 2
    assert s["loop"]["result_written"] is True


# ---------------------------------------------------------------- protected paths and review rules
def test_write_scopes_and_protected_paths(roomy):
    s = happy_scripts()
    s["coder"] = [msg("", [call("write_file", {"path": ".ssa/mas/messages/x.json", "content": "{}"}, "c1"),
                           call("write_file", {"path": ".ssa/result.json", "content": result_json()}, "c2"),
                           call("edit_file", {"path": "paper/paper.txt", "old_text": "a", "new_text": "b"}, "c3"),
                           call("write_file", {"path": "repo/out/r.json", "content": "{}"}, "c4")]),
                  msg("", [call("submit_work_report", REPORT, "c5")])]
    s["planner"] = [msg("", [call("select_target_model", SELECT, "p1"),
                             call("write_file", {"path": "repo/notes.txt", "content": "x"}, "p1b"),
                             call("run_python", {"code": "print(1)"}, "p1c")]),
                    msg("", [call("submit_plan", PLAN, "p2")])]
    s["evaluator"] = [msg("", [call("edit_file", {"path": "repo/out/r.json", "old_text": "{}", "new_text": "{1}"}, "e0"),
                               call("write_file", {"path": "repo/out/r.json", "content": "tamper"}, "e0b"),
                               call("run_shell", {"command": "ls"}, "e1"),
                               call("write_file", {"path": ".ssa/result.json", "content": result_json()}, "e2")]),
                      msg("", [call("submit_review", REVIEW_OK, "e3")])]
    summary, _, _ = go_mas(roomy, s)
    g = guards(summary)
    assert g.count("protected_path") == 2                       # messages dir and result.json (coder)
    assert g.count("tool_not_allowed") == 2                     # planner run_python, evaluator edit_file
    assert g.count("write_outside_scope") == 2                  # planner notes in repo, evaluator tamper
    assert summary["mas"]["result_writer"] == "evaluator"
    assert Path(summary["workspace"], "repo", "out", "r.json").read_text() == "{}"
    assert not Path(summary["workspace"], ".ssa", "mas", "messages", "x.json").exists()


def test_review_needs_result_file_and_an_executed_command(roomy):
    s = happy_scripts()
    s["evaluator"] = [msg("", [call("submit_review", REVIEW_OK, "e0")]),                       # no result.json
                      msg("", [call("write_file", {"path": ".ssa/result.json", "content": result_json()}, "e1")]),
                      msg("", [call("submit_review", REVIEW_OK, "e2")]),                       # nothing executed
                      msg("", [call("run_shell", {"command": "ls"}, "e3")]),
                      msg("", [call("submit_review", REVIEW_OK, "e4")])]
    summary, _, _ = go_mas(roomy, s, params=write_params(roomy[1], turn_caps={"evaluator": 6}))
    assert guards(summary)[:2] == ["result_missing", "accept_without_evidence"]
    assert summary["mas"]["finish"]["outcome"] == "accepted"


def test_review_checks_must_cite_evidence(roomy):
    s = happy_scripts()
    bad = {**REVIEW_OK, "checks": [{"name": "x", "passed": True, "evidence": " "}]}
    s["evaluator"].insert(2, msg("", [call("submit_review", bad, "e2b")]))
    summary, _, _ = go_mas(roomy, s)
    assert "schema_invalid" in guards(summary) and summary["mas"]["finish"]["outcome"] == "accepted"


def test_oversized_messages_are_rejected(roomy):
    s = happy_scripts()
    big = {**PLAN, "risks": ["x" * 13000]}
    s["planner"].insert(1, msg("", [call("submit_plan", big, "p1b")]))
    summary, _, _ = go_mas(roomy, s)
    assert "schema_invalid" in guards(summary) and summary["mas"]["finish"]["outcome"] == "accepted"


# ---------------------------------------------------------------- budget, caps, reserve, loops
def test_shared_step_budget_stops_the_whole_run(setup):
    limits(setup, max_steps=4)
    s, llm, _ = go_mas(setup, happy_scripts())
    assert s["loop"]["stop_reason"] == "max_steps" and s["loop"]["steps"] == 4
    assert s["status"] == "finished" and s["mas"]["finish"] is None
    assert [r for r, *_ in llm.seen] == ["planner", "planner", "orchestrator", "coder"]


def test_tool_call_budget_counts_environment_calls_across_roles(setup):
    limits(setup, max_tool_calls=2)
    s, _, _ = go_mas(setup, happy_scripts())
    assert s["loop"]["stop_reason"] == "max_tool_calls"
    assert s["loop"]["tool_calls"] == 2           # select_target_model (planner) + coder write


def test_cost_limit_spans_all_roles(setup):
    limits(setup, max_agent_cost_usd=0.45)
    s, _, _ = go_mas(setup, happy_scripts(), cost=0.1)
    assert s["loop"]["stop_reason"] == "cost_limit" and s["loop"]["steps"] == 5


def test_llm_error_stops_the_run_like_the_single_agent(roomy):
    from ssa.llm_client import LLMError
    s = happy_scripts()
    s["coder"] = [LLMError("boom")]
    summary, _, _ = go_mas(roomy, s)
    assert summary["loop"]["stop_reason"] == "llm_error" and "boom" in summary["loop"]["error"]


def test_missing_terminal_call_is_nudged_then_closed_with_a_synthetic_report(roomy):
    s = happy_scripts()
    s["coder"] = [msg("I am done."), msg("Really done."), msg("Still done.")]
    summary, _, _ = go_mas(roomy, s, params=write_params(roomy[1], missed_terminal_nudges=2))
    reports = [m for m in events(summary, "mas_message") if m["type"] == "work_report"]
    assert reports[0]["synthetic"] is True and reports[0]["body"]["status"] == "partial"
    ends = [e for e in events(summary, "mas_turn_end") if e["role"] == "coder"]
    assert ends[0]["end_reason"] == "missed_terminal" and ends[0]["steps"] == 3
    assert guards(summary).count("missed_terminal") == 2 and "synthetic_message" in guards(summary)


def test_turn_cap_closes_a_turn_with_a_reminder_first(roomy):
    s = happy_scripts()
    s["coder"] = [msg("", [call("list_files", {}, f"c{i}")]) for i in range(3)]
    summary, llm, _ = go_mas(roomy, s, params=write_params(roomy[1], turn_caps={"coder": 3}))
    coder_turn = [e for e in events(summary, "mas_turn_end") if e["role"] == "coder"][0]
    assert coder_turn["end_reason"] == "turn_cap" and coder_turn["steps"] == 3
    last = [mm for r, _, mm in llm.seen if r == "coder"][-1]
    assert any(m["role"] == "user" and "Turn budget" in m["content"] for m in last)
    assert [m for m in events(summary, "mas_message") if m["type"] == "work_report"][0]["synthetic"]


def test_evaluation_reserve_closes_the_coder_turn_and_forces_the_evaluator(setup):
    limits(setup, max_steps=36)                    # reserve is capped at max_steps // 6 = 6 steps
    s = happy_scripts()
    s["coder"] = [msg("", [call("list_files", {}, f"c{i}")]) for i in range(40)]
    s["orchestrator"] = s["orchestrator"][:1] + s["orchestrator"][2:]
    params = write_params(setup[1], reserve_for_evaluation={"steps": 6, "active_s": 0})
    summary, llm, _ = go_mas(setup, s, params=params)
    coder_end = [e for e in events(summary, "mas_turn_end") if e["role"] == "coder"][0]
    assert coder_end["end_reason"] == "evaluation_reserve" and coder_end["steps"] == 27
    assert [e["reason"] for e in events(summary, "mas_forced_handoff")][0] == "evaluation_reserve"
    assert [e["role"] for e in events(summary, "mas_turn_end")][2:4] == ["coder", "evaluator"]
    assert summary["mas"]["finish"]["outcome"] == "accepted" and summary["loop"]["steps"] <= 36


def test_reserve_is_capped_for_small_limits_so_smoke_runs_can_work(setup):
    from mas.controller import Controller
    from mas.params import parse_params
    import yaml
    from tests.mas_helpers import ROOT
    p = parse_params(yaml.safe_load((ROOT / "mas" / "mas_config.yaml").read_text()))
    from ssa.agent_loop import LoopLimits
    std = Controller(p, LoopLimits(120, 200, 18000, 10.0))
    smoke = Controller(p, LoopLimits(5, 15, 900, 0.25))
    assert (std.reserve_steps, std.reserve_active_s) == (20, 1200)
    assert (smoke.reserve_steps, smoke.reserve_active_s) == (0, 225)


def test_orchestrator_without_a_legal_decision_is_finished_by_the_controller(roomy):
    s = happy_scripts()
    s["orchestrator"] = [msg("", [call("finish", FINISH_OK, f"o{i}")]) for i in range(4)]
    summary, _, _ = go_mas(roomy, s)
    assert summary["mas"]["finish"]["forced"].startswith("orchestrator_no_decision")
    assert guards(summary).count("finish_refused") == 4 and summary["loop"]["stop_reason"] == "completed"


def test_revision_cap_forces_an_unresolved_finish(roomy):
    s = happy_scripts()
    s["orchestrator"] = [msg("", [call("dispatch", DISPATCH_CODER, "o1")]),
                         msg("", [call("dispatch", DISPATCH_EVAL, "o2")]),
                         msg("", [call("dispatch", DISPATCH_CODER, "o3")]),
                         msg("", [call("dispatch", DISPATCH_EVAL, "o4")])]
    revise = [msg("", [call("run_shell", {"command": "ls"}, "e1")]),
              msg("", [call("write_file", {"path": ".ssa/result.json", "content": result_json()}, "e2")]),
              msg("", [call("submit_review", REVIEW_REVISE, "e3")])]
    s["evaluator"] = revise + [msg("", [call("run_shell", {"command": "ls"}, "e4")]),
                               msg("", [call("write_file", {"path": ".ssa/result.json",
                                                            "content": result_json(scoring_command="python3 s2.py")},
                                             "e4b")]),
                               msg("", [call("submit_review", REVIEW_REVISE, "e5")])]
    s["coder"] = s["coder"] + [msg("", [call("submit_work_report", REPORT, "c3")])]
    summary, _, _ = go_mas(roomy, s, params=write_params(roomy[1], max_revision_cycles=1))
    assert summary["mas"]["finish"]["forced"] == "revision_cap" and summary["mas"]["finish"]["outcome"] == "unresolved"
    assert summary["mas"]["coordination"]["revision_cycles"] == 1
    assert summary["mas"]["coordination"]["forced_handoffs"] == 1
    assert summary["loop"]["stop_reason"] == "completed"


def test_no_plan_gives_the_orchestrator_a_notice_and_a_bounded_replan(roomy):
    s = happy_scripts()
    s["planner"] = [msg("no tools"), msg("none"), msg("still none"),     # first turn: no plan
                    msg("", [call("select_target_model", SELECT, "p1")]),
                    msg("", [call("submit_plan", PLAN, "p2")])]           # re-plan succeeds
    s["orchestrator"] = [msg("", [call("dispatch", {"to": "planner", "instruction": "plan", "reason": "none"}, "o0")]),
                         msg("", [call("dispatch", DISPATCH_CODER, "o1")]),
                         msg("", [call("dispatch", DISPATCH_EVAL, "o2")]),
                         msg("", [call("finish", FINISH_OK, "o3")])]
    summary, llm, _ = go_mas(roomy, s)
    notice = next(m["content"] for m in llm.first_message("orchestrator") if m["role"] == "user")
    assert "without a valid plan (missed_terminal)" in notice
    assert summary["mas"]["coordination"]["replans"] == 1 and summary["mas"]["finish"]["outcome"] == "accepted"


def test_fabricated_claim_without_outputs_is_not_accepted(roomy):
    s = happy_scripts()
    s["coder"] = [msg("", [call("submit_work_report", {**REPORT, "raw_outputs": [], "measured_value": 4.43}, "c1")])]
    s["evaluator"] = [msg("", [call("run_shell", {"command": "ls repo/out"}, "e1")]),
                      msg("", [call("submit_review", {**REVIEW_OK, "verdict": "cannot_verify",
                                                      "recomputed_value": None, "result_written": False}, "e2")])]
    s["orchestrator"] = [msg("", [call("dispatch", DISPATCH_CODER, "o1")]),
                         msg("", [call("dispatch", DISPATCH_EVAL, "o2")]),
                         msg("", [call("finish", {"outcome": "unresolved", "summary": "nothing verifiable"}, "o3")])]
    summary, _, _ = go_mas(roomy, s)
    assert summary["loop"]["result_written"] is False and summary["mas"]["last_review_verdict"] == "cannot_verify"
    assert summary["mas"]["finish"]["outcome"] == "unresolved"


def test_harness_crash_still_writes_summary_with_mas_block(roomy):
    s = happy_scripts()
    s["coder"] = [RuntimeError("bug")]
    summary, _, meter = go_mas(roomy, s)
    assert summary["status"] == "harness_error" and "run_end" in meter.snapshots
    assert "roles" in summary["mas"]
