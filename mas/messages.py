"""Structured inter-role messages: schemas, validation, storage and verbatim rendering.

Every message is validated against a small JSON-Schema subset, written to
/workspace/.ssa/mas/messages/ by the harness, logged to the trace as `mas_message`, and
forwarded to the next role as rendered text (never re-written by an LLM).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

MESSAGES_RELDIR = ".ssa/mas/messages"
PROTECTED_RELDIR = ".ssa/mas"

STR: dict[str, Any] = {"type": "string"}
NUM_OR_NULL: dict[str, Any] = {"type": ["number", "null"]}


def _arr(items: dict[str, Any]) -> dict[str, Any]:
    return {"type": "array", "items": items}


def _obj(props: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {"type": "object", "properties": props, "required": required}


PLAN_SCHEMA = _obj({
    "target": _obj({"metric": STR, "paper_value": NUM_OR_NULL, "condition": STR, "table_ref": STR,
                    "source_location": STR}, ["metric", "paper_value", "condition", "table_ref"]),
    "method": _obj({"entrypoints": _arr(STR), "scoring_command": STR, "how_metric_is_computed": STR},
                   ["entrypoints", "scoring_command", "how_metric_is_computed"]),
    "steps": _arr(_obj({"id": STR, "title": STR, "details": STR}, ["id", "title"])),
    "expected_raw_outputs": _arr(STR),
    "acceptance_checks": _arr(STR),
    "risks": _arr(STR),
    "unknowns": _arr(STR),
}, ["target", "method", "steps", "expected_raw_outputs", "acceptance_checks", "risks", "unknowns"])

WORK_REPORT_SCHEMA = _obj({
    "status": {"type": "string", "enum": ["done", "partial", "blocked"]},
    "summary": STR,
    "commands": _arr(_obj({"command": STR, "purpose": STR, "exit_code": {"type": ["integer", "null"]}},
                          ["command", "purpose"])),
    "raw_outputs": _arr(STR),
    "scoring_command": STR,
    "measured_value": NUM_OR_NULL,
    "deviations": _arr(STR),
    "issues": _arr(STR),
}, ["status", "summary", "commands", "raw_outputs", "scoring_command", "measured_value",
    "deviations", "issues"])

REVIEW_SCHEMA = _obj({
    "verdict": {"type": "string", "enum": ["accept", "revise", "cannot_verify"]},
    "recomputed_value": NUM_OR_NULL,
    "claimed_value": NUM_OR_NULL,
    "checks": _arr(_obj({"name": STR, "passed": {"type": "boolean"},
                         "evidence": {"type": "string", "minLength": 1}},
                        ["name", "passed", "evidence"])),
    "executed_settings": STR,
    "findings": _arr(STR),
    "required_fixes": _arr(STR),
    "result_written": {"type": "boolean"},
}, ["verdict", "recomputed_value", "claimed_value", "checks", "executed_settings", "findings",
    "required_fixes", "result_written"])

DISPATCH_SCHEMA = _obj({
    "to": {"type": "string", "enum": ["planner", "coder", "evaluator"]},
    "instruction": {"type": "string", "minLength": 1},
    "reason": STR,
}, ["to", "instruction", "reason"])

FINISH_SCHEMA = _obj({
    "outcome": {"type": "string", "enum": ["accepted", "unresolved", "infeasible"]},
    "summary": STR,
}, ["outcome", "summary"])

SCHEMAS = {"plan": PLAN_SCHEMA, "work_report": WORK_REPORT_SCHEMA, "review": REVIEW_SCHEMA,
           "dispatch": DISPATCH_SCHEMA, "finish": FINISH_SCHEMA}


def _type_ok(value: Any, t: str) -> bool:
    if t == "string":
        return isinstance(value, str)
    if t == "boolean":
        return isinstance(value, bool)
    if t == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if t == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if t == "null":
        return value is None
    if t == "array":
        return isinstance(value, list)
    if t == "object":
        return isinstance(value, dict)
    return False


def validate(value: Any, schema: dict[str, Any], path: str = "") -> list[str]:
    """Problems with `value` against a JSON-Schema subset; an empty list means valid."""
    where = path or "message"
    types = schema.get("type")
    types = [types] if isinstance(types, str) else list(types or [])
    if types and not any(_type_ok(value, t) for t in types):
        return [f"{where} must be {' or '.join(types)}"]
    if "enum" in schema and value not in schema["enum"]:
        return [f"{where} must be one of {schema['enum']}"]
    errors: list[str] = []
    if isinstance(value, str) and len(value.strip()) < schema.get("minLength", 0):
        errors.append(f"{where} must not be empty")
    if isinstance(value, dict) and "properties" in schema:
        for key in schema.get("required", []):
            if key not in value:
                errors.append(f"missing field '{path + '.' if path else ''}{key}'")
        for key, sub in schema["properties"].items():
            if key in value:
                errors += validate(value[key], sub, f"{path + '.' if path else ''}{key}")
    if isinstance(value, list) and "items" in schema:
        for i, item in enumerate(value):
            errors += validate(item, schema["items"], f"{where}[{i}]")
    return errors


def validate_body(msg_type: str, body: Any, max_chars: int) -> list[str]:
    """Schema problems, unknown top-level fields and size problems for one message body."""
    schema = SCHEMAS[msg_type]
    errors = validate(body, schema)
    if isinstance(body, dict):
        unknown = sorted(set(body) - set(schema["properties"]))
        if unknown:
            errors.append(f"unknown field(s) {unknown}; allowed: {sorted(schema['properties'])}")
        size = len(json.dumps(body, ensure_ascii=False))
        if size > max_chars:
            errors.append(f"message body is {size} characters; the limit is {max_chars}. "
                          f"Put long evidence in a file under /workspace and cite its path")
    return errors


@dataclass
class Message:
    id: str
    frm: str
    to: str
    type: str
    turn: int
    step: int
    refs: list[str]
    synthetic: bool
    body: dict[str, Any]
    call_id: str | None = None          # tool-call id of the hand-off call that produced the message

    def envelope(self) -> dict[str, Any]:
        d = asdict(self)
        d["from"] = d.pop("frm")
        return d


def render(msg: Message) -> str:
    """The exact text a recipient receives for a message."""
    tag = " | synthetic (written by the harness, not by the role)" if msg.synthetic else ""
    head = f"[message {msg.id} | from {msg.frm} | to {msg.to} | type {msg.type} | step {msg.step}{tag}]"
    return head + "\n" + json.dumps(msg.body, indent=2, ensure_ascii=False)


@dataclass
class MessageStore:
    workspace: Path
    logger: Any
    messages: list[Message] = field(default_factory=list)

    def add(self, *, frm: str, to: str, type: str, turn: int, step: int, body: dict[str, Any],
            refs: list[str] | None = None, synthetic: bool = False, call_id: str | None = None) -> Message:
        msg = Message(f"m{len(self.messages) + 1:03d}", frm, to, type, turn, step,
                      list(refs or []), synthetic, body, call_id)
        self.messages.append(msg)
        folder = Path(self.workspace) / MESSAGES_RELDIR
        folder.mkdir(parents=True, exist_ok=True)
        data = json.dumps(msg.envelope(), indent=2, ensure_ascii=False)
        (folder / f"{msg.id[1:]}_{frm}_to_{to}_{type}.json").write_text(data, encoding="utf-8")
        self.logger.log("mas_message", {
            "id": msg.id, "from": frm, "to": to, "type": type, "turn": turn, "step": step,
            "refs": msg.refs, "synthetic": synthetic, "call_id": call_id, "size_chars": len(data),
            "sha256": hashlib.sha256(data.encode("utf-8")).hexdigest(), "body": body})
        return msg

    def by_id(self, msg_id: str) -> Message | None:
        return next((m for m in self.messages if m.id == msg_id), None)
