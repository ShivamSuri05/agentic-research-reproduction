"""Role-restricted views of the shared ToolRegistry, and the hand-off (terminal) tool schemas.

Environment tools are the single-agent harness's own handlers (one registry, one call counter,
one tool_outputs folder). A view can only narrow what a role may call, never add an
environment tool. The hand-off tools carry structured messages and have no environment effect.
"""
from __future__ import annotations

import json
from typing import Any, Callable

from ssa.tools import TOOL_SCHEMAS, ToolError, ToolOutcome, ToolRegistry, _fn

from .messages import (DISPATCH_SCHEMA, FINISH_SCHEMA, PLAN_SCHEMA, PROTECTED_RELDIR, REVIEW_SCHEMA,
                       WORK_REPORT_SCHEMA)
from .prompts import TERMINAL_DESCRIPTIONS

RESULT_RELPATH = ".ssa/result.json"

ENV_TOOLS: dict[str, tuple[str, ...]] = {
    "planner": ("run_shell", "read_file", "write_file", "list_files", "select_target_model"),
    "coder": ("run_shell", "run_python", "read_file", "write_file", "edit_file", "list_files"),
    "evaluator": ("run_shell", "run_python", "read_file", "write_file", "list_files"),
    "orchestrator": (),
}
TERMINAL_TOOLS: dict[str, tuple[str, ...]] = {
    "planner": ("submit_plan",), "coder": ("submit_work_report",),
    "evaluator": ("submit_review",), "orchestrator": ("dispatch", "finish"),
}
SCRATCH: dict[str, str] = {"planner": ".ssa/scratch/planner/", "evaluator": ".ssa/scratch/evaluator/"}
EXEC_TOOLS = ("run_shell", "run_python")
WRITE_TOOLS = ("write_file", "edit_file")

_TERMINAL_SCHEMAS = {
    "submit_plan": PLAN_SCHEMA, "submit_work_report": WORK_REPORT_SCHEMA,
    "submit_review": REVIEW_SCHEMA, "dispatch": DISPATCH_SCHEMA, "finish": FINISH_SCHEMA,
}
TERMINAL_MESSAGE_TYPE = {"submit_plan": "plan", "submit_work_report": "work_report",
                         "submit_review": "review", "dispatch": "dispatch", "finish": "finish"}

HANDOFF_SCHEMAS: dict[str, dict] = {
    name: _fn(name, TERMINAL_DESCRIPTIONS[name], dict(s["properties"]), list(s["required"]))
    for name, s in _TERMINAL_SCHEMAS.items()
}


class RoleToolView:
    """What one role may call. `call` runs environment tools only; hand-offs are the engine's."""

    def __init__(self, registry: ToolRegistry, role: str, logger: Any,
                 guard: Callable[[str, str, str], None],
                 on_target_text: Callable[[str], None] | None = None) -> None:
        self.registry = registry
        self.role = role
        self.logger = logger
        self.guard = guard
        self.on_target_text = on_target_text
        self.allowed = set(ENV_TOOLS[role])
        self.result_tool_writes = 0       # successful file-tool writes to .ssa/result.json

    # ------------------------------------------------------------ schemas
    @property
    def schemas(self) -> list[dict]:
        selected = bool(self.registry.run_state.get("target_model"))
        env = [s for s in TOOL_SCHEMAS if s["function"]["name"] in self.allowed
               and not (s["function"]["name"] == "select_target_model" and selected)]
        return env + [HANDOFF_SCHEMAS[n] for n in TERMINAL_TOOLS[self.role]]

    @property
    def tool_names(self) -> list[str]:
        return [s["function"]["name"] for s in self.schemas]

    # ------------------------------------------------------------ calls
    def _blocked(self, name: str, arguments: Any, call_id: str, rule: str, text: str) -> ToolOutcome:
        reg = self.registry
        reg.calls += 1
        self.logger.log("tool_call", {"id": call_id, "n": reg.calls, "name": name, "arguments": arguments})
        out = ToolOutcome(name, False, f"ERROR: {text}")
        self.logger.log("tool_result", {"id": call_id, "n": reg.calls, "name": name, "ok": False,
                                        "text": out.text, "blocked_by": rule})
        self.guard(rule, self.role, f"{name}: {text}")
        return out

    def _write_target(self, arguments: Any) -> str | None:
        """Workspace-relative path a write would touch, or None if it cannot be resolved."""
        try:
            args = json.loads(arguments.strip() or "{}") if isinstance(arguments, str) else (arguments or {})
            host = self.registry.resolve(str(args.get("path", "")), for_write=True)
            return host.relative_to(self.registry.ws).as_posix()
        except (ToolError, ValueError, AttributeError, json.JSONDecodeError):
            return None                                   # the registry reports the real error

    def call(self, name: str, arguments: Any, call_id: str) -> ToolOutcome:
        rel: str | None = None
        if name not in self.allowed:
            return self._blocked(name, arguments, call_id, "tool_not_allowed",
                                 f"the {self.role} role cannot use '{name}'. "
                                 f"Available: {sorted(self.tool_names)}")
        if name == "select_target_model" and self.registry.run_state.get("target_model"):
            return self._blocked(name, arguments, call_id, "tool_not_allowed",
                                 "the target is already selected; do not change it")
        if name in WRITE_TOOLS:
            rel = self._write_target(arguments)
            if rel is not None:
                if rel == PROTECTED_RELDIR or rel.startswith(PROTECTED_RELDIR + "/"):
                    return self._blocked(name, arguments, call_id, "protected_path",
                                         f"{rel} is written by the harness only")
                if rel == RESULT_RELPATH and self.role != "evaluator":
                    return self._blocked(name, arguments, call_id, "protected_path",
                                         f"{rel} is written by the evaluator only")
                scratch = SCRATCH.get(self.role)
                if scratch and not rel.startswith(scratch) and not (
                        self.role == "evaluator" and rel == RESULT_RELPATH):
                    allowed = scratch + ("* and " + RESULT_RELPATH if self.role == "evaluator" else "*")
                    return self._blocked(name, arguments, call_id, "write_outside_scope",
                                         f"the {self.role} role may only write {allowed}")
        outcome = self.registry.call(name, arguments, call_id=call_id)
        if name in WRITE_TOOLS and outcome.ok and rel == RESULT_RELPATH:
            self.result_tool_writes += 1
        if name == "select_target_model" and outcome.ok and self.on_target_text:
            self.on_target_text(outcome.text)
        return outcome
