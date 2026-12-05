"""Deterministic controller: state, legality of hand-offs, budget reserve. Pure logic, no LLM.

The Orchestrator LLM proposes the next hand-off; this module decides whether it is legal.
Illegal proposals are not executed (the engine logs a `mas_guard` event and returns the reason).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ssa.agent_loop import LoopLimits, LoopOutcome

from .messages import Message
from .params import MasParams


@dataclass
class MasState:
    target_brief: str | None = None
    plan: Message | None = None
    report: Message | None = None           # latest work_report
    review: Message | None = None           # latest review
    report_reviewed: bool = False           # the latest work_report has a review after it
    revision_cycles: int = 0
    replans: int = 0
    coder_turns: int = 0
    evaluator_turns: int = 0
    planner_turns: int = 0
    finish_refused_once: bool = False
    result_valid: bool = False              # .ssa/result.json validates (checked by the engine)

    @property
    def unreviewed_report(self) -> bool:
        return self.report is not None and not self.report_reviewed

    @property
    def accepted(self) -> bool:
        return (self.review is not None and self.review.body.get("verdict") == "accept"
                and self.report_reviewed and self.result_valid)


class Controller:
    def __init__(self, params: MasParams, limits: LoopLimits) -> None:
        self.p = params
        self.limits = limits
        # Capped so that small limits (smoke runs) are not consumed by the reserve; at the standard
        # limits (180 steps, 18000 s) this equals the configured 20 steps and 1,200 s.
        self.reserve_steps = min(params.reserve_steps, limits.max_steps // 6)
        self.reserve_active_s = min(params.reserve_active_s, limits.wall_clock_s / 4)
        self.s = MasState()

    # ------------------------------------------------------------ budget
    def reserve_hit(self, out: LoopOutcome) -> bool:
        """The evaluation reserve is reached: little enough budget is left that review must start now."""
        return (self.limits.max_steps - out.steps <= self.reserve_steps
                or self.time_reserve_hit(out))

    def time_reserve_hit(self, out: LoopOutcome) -> bool:
        return self.limits.wall_clock_s - out.elapsed_active_s <= self.reserve_active_s

    def turn_cap(self, role: str, out: LoopOutcome) -> tuple[int, str]:
        """(cap on LLM steps for a turn starting now, the reason if the cap is below the role's base)."""
        base = self.p.turn_caps[role]
        left = self.limits.max_steps - out.steps
        if role == "coder":
            by_reserve = max(1, left - self.reserve_steps)
            if by_reserve < base:
                return by_reserve, "evaluation_reserve"
        if role == "evaluator":
            by_left = max(1, left - 2)          # keep room for the orchestrator's closing call
            if by_left < base:
                return by_left, "turn_cap"
        return base, "turn_cap"

    # ------------------------------------------------------------ legality
    def check_dispatch(self, to: str, out: LoopOutcome, target_selected: bool) -> str | None:
        s = self.s
        if to == "coder":
            if s.plan is None or not target_selected:
                return "no plan exists yet (and the target must be selected first); dispatch the planner"
            if s.unreviewed_report:
                return "the latest work report has not been reviewed; dispatch the evaluator first"
            if s.review is not None and s.review.body.get("verdict") == "accept" and s.result_valid:
                return "the evaluator already accepted the result; call finish"
            if s.review is not None:
                if s.revision_cycles >= self.p.max_revision_cycles:
                    return f"the revision limit ({self.p.max_revision_cycles}) is reached; call finish"
                if self.reserve_hit(out):
                    return "too little budget is left for another coding cycle plus review; call finish"
            return None
        if to == "evaluator":
            if s.report is None:
                return "there is no work report to verify yet"
            if not s.unreviewed_report:
                return "the latest work report was already reviewed"
            return None
        if to == "planner":
            if s.replans >= self.p.max_replans:
                return f"the re-plan limit ({self.p.max_replans}) is reached"
            blocked = (s.plan is None
                       or (s.report is not None and s.report.body.get("status") == "blocked")
                       or (s.review is not None and s.review.body.get("verdict") == "cannot_verify"))
            if not blocked:
                return "re-planning needs a missing plan, a blocked work report or a cannot_verify review"
            return None
        return f"unknown recipient '{to}'"

    def check_finish(self, outcome: str, out: LoopOutcome) -> str | None:
        s = self.s
        if outcome == "accepted":
            if not s.accepted:
                return ("finish(accepted) is only allowed after an evaluator accept review with a "
                        "valid /workspace/.ssa/result.json")
            return None
        if s.unreviewed_report and s.report.body.get("raw_outputs") and not s.finish_refused_once:
            s.finish_refused_once = True
            return "an unreviewed work report with raw outputs exists; dispatch the evaluator first"
        blocked = (s.plan is None or s.evaluator_turns >= 1
                   or (s.report is not None and s.report.body.get("status") == "blocked")
                   or s.revision_cycles >= self.p.max_revision_cycles or self.reserve_hit(out))
        if not blocked:
            return ("work has not been attempted and verified yet: dispatch the coder (and then the "
                    "evaluator), or wait for a blocked report, before finishing unresolved")
        return None

    # ------------------------------------------------------------ transitions
    def on_plan(self, msg: Message) -> None:
        if self.s.plan is not None and self.s.report is not None:
            self.s.report_reviewed = True      # a re-plan supersedes the report written against the old plan
        self.s.plan = msg

    def on_report(self, msg: Message) -> None:
        self.s.report = msg
        self.s.report_reviewed = False
        self.s.finish_refused_once = False

    def on_review(self, msg: Message, result_valid: bool) -> None:
        self.s.review = msg
        self.s.report_reviewed = True
        self.s.result_valid = result_valid

    def on_dispatch(self, to: str) -> None:
        s = self.s
        if to == "coder" and s.review is not None:
            s.revision_cycles += 1
        if to == "planner":
            s.replans += 1

    def revision_exhausted(self, out: LoopOutcome) -> bool:
        return self.s.revision_cycles >= self.p.max_revision_cycles or self.reserve_hit(out)

    def snapshot(self) -> dict[str, Any]:
        s = self.s
        return {"revision_cycles": s.revision_cycles, "replans": s.replans,
                "coder_turns": s.coder_turns, "evaluator_turns": s.evaluator_turns,
                "planner_turns": s.planner_turns}
