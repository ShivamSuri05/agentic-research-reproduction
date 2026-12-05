"""The multi-agent run: role turns, hand-offs, shared budget, trace and summary.

One shared LoopOutcome counts steps and environment tool calls across all roles; the run-level
limit check is the single-agent loop's own function (ssa.agent_loop.limit_stop_reason).
Roles keep separate append-only histories. Inter-role messages are validated, logged, stored in
the workspace and forwarded verbatim. See docs/06_mas/MAS_Design.md.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any

from ssa.agent_loop import LoopOutcome, limit_stop_reason, llm_failure_reason, sync_clock
from ssa.llm_client import LLMError
from ssa.orchestrator import ArmContext
from ssa.result_contract import RESULT_RELPATH, validate_result

from . import prompts as P
from .controller import Controller
from .messages import Message, MessageStore, render, validate_body
from .params import ROLES, MasParams
from .tool_view import (EXEC_TOOLS, TERMINAL_MESSAGE_TYPE, TERMINAL_TOOLS, RoleToolView)

# After select_target_model the planner always gets at least this many further steps in that turn
# to write its plan, even if its turn cap is already used up.
PLANNER_STEPS_AFTER_SELECTION = 5
# Length of the verbatim excerpt of a role's last reasoning/reply carried by a harness-written message.
LAST_WORDS_CHARS = 2000


@dataclass
class RoleStats:
    turns: int = 0
    steps: int = 0
    env_tool_calls: int = 0
    handoff_calls: int = 0
    active_s: float = 0.0


@dataclass
class TurnResult:
    role: str
    end_reason: str
    message: Message | None = None
    decision: dict[str, Any] | None = None
    steps: int = 0
    last_words: str = ""


def _args(raw: Any) -> tuple[dict[str, Any] | None, str | None]:
    if isinstance(raw, dict):
        return raw, None
    try:
        value = json.loads((raw or "").strip() or "{}")
    except json.JSONDecodeError as exc:
        return None, f"arguments are not valid JSON ({exc})"
    return (value, None) if isinstance(value, dict) else (None, "arguments must be a JSON object")


class MasEngine:
    def __init__(self, ctx: ArmContext, params: MasParams, static_summary: dict[str, Any]) -> None:
        self.ctx = ctx
        self.p = params
        self.static = static_summary
        self.lg = ctx.logger
        self.reg = ctx.tools
        self.out = LoopOutcome()
        self.ctrl = Controller(params, ctx.limits)
        self.store = MessageStore(ctx.workspace, ctx.logger)
        self.histories: dict[str, list[dict[str, Any]]] = {}
        self.started: set[str] = set()
        self.seen: dict[str, set[str]] = {r: set() for r in ROLES}
        self.stats = {r: RoleStats() for r in ROLES}
        self.guards: Counter[str] = Counter()
        self.handoffs: list[dict[str, Any]] = []
        self.forced = 0
        self.turn_n = 0
        self.stopped: str | None = None
        self.finish: dict[str, Any] | None = None
        self.target_calls = 0
        self.result_writes: list[dict[str, Any]] = []
        self.views = {r: RoleToolView(ctx.tools, r, ctx.logger, self._guard, self._on_target_text)
                      for r in ROLES}

    # ------------------------------------------------------------ small helpers
    def _guard(self, rule: str, role: str, detail: str) -> None:
        self.guards[rule] += 1
        self.lg.log("mas_guard", {"rule": rule, "role": role, "detail": detail, "turn": self.turn_n,
                                  "step": self.out.steps})

    def _on_target_text(self, text: str) -> None:
        if self.ctrl.s.target_brief is None:
            self.ctrl.s.target_brief = text

    def _selected(self) -> bool:
        return bool(self.reg.run_state.get("target_model"))

    def _result_state(self) -> tuple[str | None, list[str]]:
        p = self.ctx.workspace / RESULT_RELPATH
        if not p.is_file():
            return None, ["/workspace/.ssa/result.json does not exist"]
        data = p.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        try:
            return sha, validate_result(json.loads(data.decode("utf-8")))
        except (ValueError, UnicodeDecodeError) as exc:
            return sha, [f"result.json is not valid JSON ({exc})"]

    def _result_stamp(self, role: str) -> tuple[Any, ...]:
        """Changes whenever result.json is (re)written, even with identical content: content hash,
        modification time and the role's file-tool writes to it (shell writes show in the first two)."""
        p = self.ctx.workspace / RESULT_RELPATH
        sha = mtime = None
        if p.is_file():
            sha = hashlib.sha256(p.read_bytes()).hexdigest()
            mtime = p.stat().st_mtime_ns
        return sha, mtime, self.views[role].result_tool_writes

    def _budget(self) -> dict[str, Any]:
        sync_clock(self.out, self.ctx.timer)
        lim, out, meter = self.ctx.limits, self.out, self.ctx.meter
        cost = meter.agent_cost_from_calls() if meter is not None else 0.0
        return {
            "steps_total": lim.max_steps, "steps_used": out.steps, "steps_left": lim.max_steps - out.steps,
            "tool_calls_total": lim.max_tool_calls, "tool_calls_used": out.tool_calls,
            "tool_calls_left": lim.max_tool_calls - out.tool_calls,
            "active_total_s": lim.wall_clock_s, "active_s": out.elapsed_active_s,
            "active_left_s": lim.wall_clock_s - out.elapsed_active_s,
            "cost_total_usd": lim.max_agent_cost_usd, "cost_usd": cost,
            "cost_left_usd": lim.max_agent_cost_usd - cost,
        }

    def _usage(self, role: str, since: int = 0, until: int | None = None) -> dict[str, Any]:
        calls = [c for c in (self.ctx.meter.calls if self.ctx.meter is not None else [])[since:until]
                 if c.phase == role]
        return {"calls": len(calls), "cost_usd": round(sum(c.cost_usd or 0.0 for c in calls), 6),
                "prompt_tokens": sum(c.prompt_tokens for c in calls),
                "completion_tokens": sum(c.completion_tokens for c in calls),
                "cached_tokens": sum(c.cached_tokens for c in calls),
                "reasoning_tokens": sum(c.reasoning_tokens for c in calls)}

    def _handoff(self, frm: str, to: str | None, decision: str, reason: str, msg: Message | None) -> None:
        rec = {"from": frm, "to": to, "decision": decision, "reason": reason,
               "message": msg.id if msg else None, "step": self.out.steps}
        self.handoffs.append(rec)
        self.lg.log("mas_handoff", {**rec, "turn": self.turn_n, "budget": self._budget()})

    # ------------------------------------------------------------ briefs (verbatim forwarding)
    def _brief(self, role: str, *, instruction: str | None = None, messages: list[Message] | None = None,
               notices: list[str] | None = None, assignment: str | None = None) -> str:
        parts: list[str] = []
        first = role not in self.started
        if first:
            parts.append(self.ctx.card)
        if assignment:
            parts.append(P.section("Your assignment", assignment))
        if first and role in ("coder", "evaluator", "orchestrator") and self.ctrl.s.target_brief:
            parts.append(P.section("Target brief (the selection-tool result, verbatim)",
                                   self.ctrl.s.target_brief))
        for m in messages or []:
            if m.id not in self.seen[role]:
                self.seen[role].add(m.id)
                parts.append(P.section(f"Message {m.id} ({m.type} from {m.frm})", render(m)))
        if instruction:
            parts.append(P.section("Instruction from the orchestrator", instruction))
        for n in notices or []:
            parts.append(P.section("Notice from the harness", n))
        if role == "orchestrator":
            parts.append(P.budget_text(self._budget()))
        self.started.add(role)
        return "\n\n".join(parts)

    def _dispatch_brief(self, to: str, instruction: str) -> str:
        s = self.ctrl.s
        if to == "planner":
            blockers = [m for m in (s.report, s.review) if m is not None]
            return self._brief("planner", instruction=instruction, messages=blockers)
        if to == "coder":
            msgs = [m for m in (s.plan, s.review) if m is not None]
            return self._brief("coder", instruction=instruction, messages=msgs)
        msgs = [m for m in (s.plan, s.report) if m is not None]
        return self._brief("evaluator", instruction=instruction, messages=msgs)

    # ------------------------------------------------------------ synthetic messages
    @staticmethod
    def _last_words(reasoning: str, content: str, limit: int = LAST_WORDS_CHARS) -> str:
        """Verbatim tail of what the role last thought and said, for a turn the harness had to close."""
        parts = []
        if reasoning.strip():
            parts.append("final reasoning: " + reasoning.strip())
        if content.strip():
            parts.append("final reply: " + content.strip())
        text = "\n".join(parts)
        if not text:
            return ""
        tail = text if len(text) <= limit else "..." + text[-limit:]
        return ("Role's last words (verbatim excerpt, extracted by the harness because the turn was "
                "closed before a hand-off): " + tail)

    def _synthetic(self, role: str, reason: str, commands: list[dict[str, Any]] | None = None,
                   last_words: str = "") -> Message | None:
        body: dict[str, Any]
        if role == "coder":
            n = len(commands or [])
            body = {"status": "partial",
                    "summary": (f"Turn closed by the harness ({reason}); no report was submitted. "
                                f"The commands executed in the turn are listed; any outputs they wrote "
                                f"are somewhere under /workspace/repo."),
                    "commands": (commands or [])[-40:], "raw_outputs": [], "scoring_command": "",
                    "measured_value": None, "deviations": [],
                    "issues": [f"synthetic: {reason}; {n} command(s) executed in the closed turn"]
                              + ([last_words] if last_words else [])}
            mtype, refs = "work_report", [m.id for m in (self.ctrl.s.plan,) if m]
        elif role == "evaluator":
            body = {"verdict": "cannot_verify", "recomputed_value": None, "claimed_value": None,
                    "checks": [], "executed_settings": "",
                    "findings": [f"synthetic: turn closed by the harness ({reason})"]
                                + ([last_words] if last_words else []),
                    "required_fixes": [], "result_written": self._result_state()[0] is not None}
            mtype = "review"
            refs = [m.id for m in (self.ctrl.s.report, self.ctrl.s.plan) if m]
        else:
            return None
        msg = self.store.add(frm=role, to="orchestrator", type=mtype, turn=self.turn_n,
                             step=self.out.steps, body=body, refs=refs, synthetic=True)
        self._accept_message(role, msg)
        return msg

    def _accept_message(self, role: str, msg: Message) -> None:
        if role == "planner":
            self.ctrl.on_plan(msg)
        elif role == "coder":
            self.ctrl.on_report(msg)
        elif role == "evaluator":
            ok = not self._result_state()[1]
            self.ctrl.on_review(msg, result_valid=ok and msg.body.get("verdict") == "accept")

    # ------------------------------------------------------------ hand-off tools
    def _terminal(self, role: str, name: str, raw_args: Any, executed_cmds: int, call_id: str,
                  stamp_before: tuple[Any, ...]) -> tuple[bool, str, Any]:
        """Returns (turn_ends, text for the role, Message or decision dict)."""
        args, err = _args(raw_args)
        if err:
            self._guard("schema_invalid", role, f"{name}: {err}")
            return False, f"ERROR: {err}", None
        mtype = TERMINAL_MESSAGE_TYPE[name]
        problems = validate_body(mtype, args, self.p.max_message_chars)
        if mtype == "dispatch" and not problems and len(args["instruction"]) > self.p.max_instruction_chars:
            problems.append(f"instruction is {len(args['instruction'])} characters; the limit is "
                            f"{self.p.max_instruction_chars}")
        if problems:
            self._guard("schema_invalid", role, f"{name}: {'; '.join(problems)[:300]}")
            return False, "ERROR: " + "; ".join(problems), None
        s = self.ctrl.s
        step = self.out.steps
        if name == "submit_plan":
            if not self._selected() or not s.target_brief:
                self._guard("submit_before_selection", role, "submit_plan before select_target_model")
                return False, "ERROR: call select_target_model before submitting the plan", None
            msg = self.store.add(frm=role, to="orchestrator", type="plan", turn=self.turn_n, step=step,
                                 body=args, call_id=call_id)
            self.ctrl.on_plan(msg)
            return True, f"plan accepted as message {msg.id} and sent to the orchestrator. Your turn is over.", msg
        if name == "submit_work_report":
            refs = [m.id for m in (s.plan, s.review) if m]
            msg = self.store.add(frm=role, to="orchestrator", type="work_report", turn=self.turn_n,
                                 step=step, body=args, refs=refs, call_id=call_id)
            self.ctrl.on_report(msg)
            return True, f"report accepted as message {msg.id} and sent to the orchestrator. Your turn is over.", msg
        if name == "submit_review":
            verdict = args["verdict"]
            _, result_problems = self._result_state()
            # A result file is only owed for a value that was actually recomputed. A revise with no
            # recomputed value (nothing was produced) needs none, so the evaluator is never pushed
            # to invent a number just to be allowed to report that there is none.
            owes_result = verdict == "accept" or (verdict == "revise" and args["recomputed_value"] is not None)
            if owes_result and result_problems:
                self._guard("result_missing", role, "; ".join(result_problems)[:300])
                return False, ("ERROR: write a valid /workspace/.ssa/result.json from your recomputed value "
                               "before submitting this verdict: " + "; ".join(result_problems)), None
            if owes_result and self._result_stamp(role) == stamp_before:
                self._guard("stale_result", role, "result.json was not written in this turn")
                return False, ("ERROR: write /workspace/.ssa/result.json from the value you recomputed in this "
                               "turn before submitting this verdict"), None
            if verdict == "accept":
                gaps = []
                if executed_cmds == 0:
                    gaps.append("you executed no command (for example the authors' scoring) in this turn")
                if args["recomputed_value"] is None:
                    gaps.append("recomputed_value is null")
                if not args["checks"]:
                    gaps.append("checks is empty")
                if not args["result_written"]:
                    gaps.append("result_written is false")
                if gaps:
                    self._guard("accept_without_evidence", role, "; ".join(gaps))
                    return False, "ERROR: accept requires evidence: " + "; ".join(gaps), None
            refs = [m.id for m in (s.report, s.plan) if m]
            msg = self.store.add(frm=role, to="orchestrator", type="review", turn=self.turn_n,
                                 step=step, body=args, refs=refs, call_id=call_id)
            self.ctrl.on_review(msg, result_valid=(not result_problems) and verdict == "accept")
            return True, f"review accepted as message {msg.id} and sent to the orchestrator. Your turn is over.", msg
        if name == "dispatch":
            problem = self.ctrl.check_dispatch(args["to"], self.out, self._selected())
            if problem:
                self._guard("illegal_dispatch", role, f"to {args['to']}: {problem}")
                return False, f"ERROR: dispatch to {args['to']} is not allowed now: {problem}", None
            last = self.store.messages[-1].id if self.store.messages else None
            msg = self.store.add(frm=role, to=args["to"], type="dispatch", turn=self.turn_n, step=step,
                                 body=args, refs=[last] if last else [], call_id=call_id)
            self.ctrl.on_dispatch(args["to"])
            self._handoff("orchestrator", args["to"], "dispatch", args["reason"], msg)
            return True, f"dispatched to {args['to']} (message {msg.id}).", {"tool": "dispatch", **args, "msg": msg}
        return self._finish_decision(role, args, call_id)

    def _finish_decision(self, role: str, args: dict[str, Any], call_id: str | None = None) -> tuple[bool, str, Any]:
        problem = self.ctrl.check_finish(args["outcome"], self.out)
        if problem:
            self._guard("finish_refused", role, f"{args['outcome']}: {problem}")
            return False, f"ERROR: finish({args['outcome']}) is not allowed now: {problem}", None
        last = self.store.messages[-1].id if self.store.messages else None
        msg = self.store.add(frm=role, to="harness", type="finish", turn=self.turn_n, step=self.out.steps,
                             body=args, refs=[last] if last else [], call_id=call_id)
        self._handoff("orchestrator", None, "finish", args["outcome"], msg)
        return True, "run finished.", {"tool": "finish", **args, "msg": msg}

    # ------------------------------------------------------------ one role turn
    def _turn(self, role: str, reason: str, brief: str) -> TurnResult:
        out, ctx = self.out, self.ctx
        self.turn_n += 1
        stats = self.stats[role]
        stats.turns += 1
        if role == "planner":
            self.ctrl.s.planner_turns += 1
        elif role == "coder":
            self.ctrl.s.coder_turns += 1
        elif role == "evaluator":
            self.ctrl.s.evaluator_turns += 1
        self.lg.set_phase(role)
        hist = self.histories.setdefault(role, [{"role": "system", "content": P.SYSTEM_PROMPTS[role]}])
        hist.append({"role": "user", "content": brief})
        view = self.views[role]
        terminals = TERMINAL_TOOLS[role]
        sync_clock(out, ctx.timer)
        cap, cap_reason = self.ctrl.turn_cap(role, out)
        self.lg.log("mas_turn_start", {
            "role": role, "turn": self.turn_n, "reason": reason, "turn_cap": cap,
            "cap_waived_until_selection": role == "planner" and not self._selected(),
            "brief_chars": len(brief), "budget": self._budget(), "tools": view.tool_names})
        stamp_before = self._result_stamp(role)
        calls_before = len(ctx.meter.calls) if ctx.meter is not None else 0
        active_before = ctx.timer.active_elapsed
        steps = misses = executed_cmds = env_calls = handoff_calls = 0
        turn_commands: list[dict[str, Any]] = []
        message: Message | None = None
        decision: dict[str, Any] | None = None
        end_reason = "turn_cap"
        selected_at: int | None = None       # planner: turn step at which the target was selected
        last_reasoning = last_content = ""

        def effective_cap() -> float:
            # The checkpoint stage is not turn-capped (the SA has no turn cap); global limits still apply.
            if role != "planner" or (self._selected() and selected_at is None):
                return cap
            if not self._selected():
                return float("inf")
            return max(cap, selected_at + PLANNER_STEPS_AFTER_SELECTION)

        while True:
            sync_clock(out, ctx.timer)
            stop = limit_stop_reason(out, ctx.limits, ctx.meter)
            if stop:
                self.stopped, end_reason = stop, "global_limit"
                break
            if steps >= effective_cap():
                end_reason = cap_reason
                break
            if role == "coder" and self.ctrl.time_reserve_hit(out):
                end_reason = "evaluation_reserve"
                break
            out.steps += 1
            steps += 1
            stats.steps += 1
            self.lg.log("agent_step", {"step": out.steps, "tool_calls_so_far": out.tool_calls,
                                       "role": role, "turn": self.turn_n})
            try:
                resp = ctx.llm.chat(hist, tools=view.schemas, tool_choice="auto", phase=role)
            except LLMError as exc:
                self.stopped, out.error, end_reason = llm_failure_reason(exc), str(exc), "error"
                break
            msg = resp["choices"][0]["message"]
            content = msg.get("content") or ""
            if (msg.get("reasoning") or "").strip():
                last_reasoning = msg["reasoning"]
            if content.strip():
                last_content = content
            calls = msg.get("tool_calls") or []
            assistant: dict[str, Any] = {"role": "assistant", "content": content}
            if calls:
                assistant["tool_calls"] = calls
            hist.append(assistant)

            if not calls:
                if role == "orchestrator":                  # plain text = finish, same legality rules
                    outcome = "accepted" if self.ctrl.s.accepted else "unresolved"
                    ok, text, dec = self._finish_decision(role, {"outcome": outcome, "summary": content})
                    if ok:
                        decision, end_reason = dec, "submitted"
                        break
                    hist.append({"role": "user", "content": text})
                    continue
                misses += 1
                if misses > self.p.missed_terminal_nudges:
                    end_reason = "missed_terminal"
                    break
                self._guard("missed_terminal", role, f"plain text reply {misses}")
                hist.append({"role": "user", "content": P.nudge_text(terminals)})
                continue

            ended = False
            for i, c in enumerate(calls):
                fn = c.get("function") or {}
                name, cid = str(fn.get("name", "")), c.get("id") or f"call_{out.steps}_{i}"
                if ended:
                    hist.append({"role": "tool", "tool_call_id": cid,
                                 "content": "ignored: your turn already ended"})
                    continue
                if name in terminals:
                    handoff_calls += 1
                    stats.handoff_calls += 1
                    self.lg.log("tool_call", {"id": cid, "name": name, "arguments": fn.get("arguments"),
                                              "handoff": True, "role": role})
                    ok, text, res = self._terminal(role, name, fn.get("arguments"), executed_cmds, cid,
                                                   stamp_before)
                    self.lg.log("tool_result", {"id": cid, "name": name, "ok": ok, "text": text,
                                                "handoff": True, "role": role})
                    hist.append({"role": "tool", "tool_call_id": cid, "content": text})
                    if ok:
                        ended = True
                        message, decision = (res, None) if isinstance(res, Message) else (None, res)
                    continue
                if out.tool_calls >= ctx.limits.max_tool_calls:
                    self.stopped = "max_tool_calls"
                    break
                if name == "select_target_model":
                    self.target_calls += 1
                res = view.call(name, fn.get("arguments"), cid)
                if name == "select_target_model" and selected_at is None and self._selected():
                    selected_at = steps
                out.tool_calls += 1
                env_calls += 1
                stats.env_tool_calls += 1
                if name in EXEC_TOOLS and "exit_code" in res.meta:     # a command really ran
                    executed_cmds += 1
                    turn_commands.append({"command": str(res.meta.get("command", ""))[:300],
                                          "purpose": "executed in the turn that was closed by the harness",
                                          "exit_code": res.meta.get("exit_code")})
                hist.append({"role": "tool", "tool_call_id": cid, "content": res.text})
            if self.stopped:
                end_reason = "global_limit"
                break
            if ended:
                end_reason = "submitted"
                break
            left = effective_cap() - steps
            if left == 2:
                hist.append({"role": "user", "content": P.reminder_text(left, terminals)})

        last_words = ""
        if message is None and decision is None and self.stopped is None:
            last_words = self._last_words(last_reasoning, last_content)
            message = self._synthetic(role, end_reason, turn_commands, last_words)
            if message is not None:
                self._guard("synthetic_message", role, end_reason)

        stats.active_s += max(0.0, ctx.timer.active_elapsed - active_before)
        if self._result_stamp(role) != stamp_before:
            self.result_writes.append({"turn": self.turn_n, "role": role, "step": out.steps})
            if role != "evaluator":
                self._guard("result_written_outside_evaluator", role, "result.json changed in a non-evaluator turn")
        usage = self._usage(role, calls_before)
        self.lg.log("mas_turn_end", {
            "role": role, "turn": self.turn_n, "end_reason": end_reason, "steps": steps,
            "env_tool_calls": env_calls, "handoff_calls": handoff_calls, **{k: usage[k] for k in (
                "cost_usd", "prompt_tokens", "completion_tokens", "cached_tokens")},
            "active_s": round(ctx.timer.active_elapsed - active_before, 3)})
        return TurnResult(role, end_reason, message, decision, steps, last_words)

    # ------------------------------------------------------------ flow
    def _force_finish(self, reason: str) -> None:
        self.forced += 1
        summary = f"Finished by the controller ({reason}); the result was not accepted."
        self.lg.log("mas_forced_handoff", {"reason": reason, "to": "finish", "turn": self.turn_n,
                                           "budget": self._budget()})
        msg = self.store.add(frm="controller", to="harness", type="finish", turn=self.turn_n,
                             step=self.out.steps, body={"outcome": "unresolved", "summary": summary},
                             synthetic=True)
        self._handoff("controller", None, "forced_finish", reason, msg)
        self.finish = {"outcome": "unresolved", "summary": summary, "forced": reason}
        self.out.final_text = summary

    def _after(self, res: TurnResult) -> tuple[str, str, str] | None:
        """Next (role, reason, brief), or None when the run is over."""
        s = self.ctrl.s
        if res.role == "planner":
            notices = [] if res.message else (
                [f"The planner's turn ended without a valid plan ({res.end_reason})."]
                + ([res.last_words] if res.last_words else []))
            self._handoff("planner", "orchestrator", "plan" if res.message else "no_plan", res.end_reason, res.message)
            return "orchestrator", "after_planner", self._brief(
                "orchestrator", messages=[res.message] if res.message else [], notices=notices)
        if res.role == "coder":
            self._handoff("coder", "orchestrator", "work_report", res.end_reason, res.message)
            sync_clock(self.out, self.ctx.timer)
            if self.ctrl.reserve_hit(self.out) and s.unreviewed_report:
                self.forced += 1
                self.lg.log("mas_forced_handoff", {"reason": "evaluation_reserve", "to": "evaluator",
                                                   "turn": self.turn_n, "budget": self._budget()})
                self._handoff("controller", "evaluator", "forced", "evaluation_reserve", None)
                return "evaluator", "forced:evaluation_reserve", self._dispatch_brief(
                    "evaluator", "Forced by the controller: the remaining team budget has reached the "
                                 "evaluation reserve. Verify the latest work report now. If that report is "
                                 "marked synthetic, inspect /workspace/repo for the outputs its commands wrote.")
            return "orchestrator", "after_coder", self._brief("orchestrator", messages=[res.message])
        if res.role == "evaluator":
            self._handoff("evaluator", "orchestrator", "review", res.end_reason, res.message)
            sync_clock(self.out, self.ctx.timer)
            verdict = (res.message.body.get("verdict") if res.message else None)
            if verdict != "accept" and self.ctrl.revision_exhausted(self.out):
                self._force_finish("revision_cap" if s.revision_cycles >= self.p.max_revision_cycles
                                   else "evaluation_reserve")
                return None
            return "orchestrator", "after_evaluator", self._brief("orchestrator", messages=[res.message])
        # orchestrator
        d = res.decision
        if d is None:
            self._force_finish(f"orchestrator_no_decision:{res.end_reason}")
            return None
        if d["tool"] == "finish":
            self.finish = {"outcome": d["outcome"], "summary": d["summary"], "forced": None}
            self.out.final_text = d["summary"]
            return None
        return d["to"], "dispatch", self._dispatch_brief(d["to"], d["instruction"])

    def _summary(self) -> dict[str, Any]:
        roles = {r: {**asdict(self.stats[r]), "active_s": round(self.stats[r].active_s, 3),
                     **self._usage(r)} for r in ROLES}
        total_steps = sum(v["steps"] for v in roles.values()) or 1
        s = self.ctrl.s
        _, result_problems = self._result_state()
        by_type = Counter(m.type for m in self.store.messages)
        return {"mas": {
            **self.static,
            "roles": roles,
            "coordination": {
                "orchestrator_steps": roles["orchestrator"]["steps"],
                "orchestrator_cost_usd": roles["orchestrator"]["cost_usd"],
                "step_share_by_role": {r: round(v["steps"] / total_steps, 4) for r, v in roles.items()},
                "messages": len(self.store.messages), "messages_by_type": dict(by_type),
                "handoffs": len(self.handoffs), "revision_cycles": s.revision_cycles,
                "replans": s.replans, "forced_handoffs": self.forced,
                "synthetic_messages": sum(1 for m in self.store.messages if m.synthetic),
                "guard_events_by_rule": dict(self.guards),
                "handoff_calls": sum(v["handoff_calls"] for v in roles.values()),
            },
            "select_target_model_calls": self.target_calls,
            "finish": self.finish,
            "result_writes": self.result_writes,
            "result_writer": self.result_writes[-1]["role"] if self.result_writes else None,
            "result_valid": not result_problems,
            "last_review_verdict": s.review.body.get("verdict") if s.review else None,
        }}

    def run(self) -> LoopOutcome:
        ctx, out = self.ctx, self.out
        env = sorted(set().union(*(v.allowed for v in self.views.values())))
        self.lg.log("agent_start", {"limits": asdict(ctx.limits), "tools": env, "system": "multi_agent",
                                    "roles": list(ROLES)})
        self.lg.log("mas_start", {"roles": {r: self.views[r].tool_names for r in ROLES}, **self.static})
        try:
            self._handoff("harness", "planner", "start", "automatic first turn", None)
            nxt: tuple[str, str, str] | None = (
                "planner", "start", self._brief("planner", assignment=P.ASSIGNMENTS["planner"]))
            while nxt is not None:
                res = self._turn(*nxt)
                if self.stopped:
                    out.stop_reason = self.stopped
                    break
                nxt = self._after(res)
                if self.stopped:                         # a forced step never starts a turn
                    break
        finally:
            sync_clock(out, ctx.timer)
            out.result_written = (ctx.workspace / RESULT_RELPATH).is_file()
            self.lg.set_phase("harness")
            ctx.extra.update(self._summary())
            self.lg.log("agent_end", out.to_dict())
        return out
