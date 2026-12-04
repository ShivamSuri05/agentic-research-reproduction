"""Agent tools for the single-agent baseline.

Seven tools, all scoped to the run workspace (/workspace inside the sandbox):
  run_shell, run_python                        executed inside the bwrap sandbox
  read_file, write_file, edit_file, list_files executed by the harness on the
                                               workspace copy, with path checks
  select_target_model                          user checkpoint (ssa/model_select.py)
Every call is logged as a tool_call + tool_result pair. Full command output is
saved outside the sandbox (output_dir) with a sha256; the model gets a clipped
head+tail version. The paper/ folder is read-only for the file tools.
"""
from __future__ import annotations

import hashlib
import json
import shlex
import uuid
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from .logger import TraceLogger
from .model_select import TOOL_SCHEMA as MODEL_SELECT_SCHEMA, select_target_model
from .sandbox import WS_IN_SANDBOX, ExecResult, Sandbox, clip

SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", ".mypy_cache", ".pytest_cache"}
READ_ONLY_DIRS = ("paper",)
MAX_LINE_CHARS = 2000
READ_HARD_CAP = 2000


class ToolError(Exception):
    """Expected tool failure; the message is shown to the model."""


@dataclass
class ToolOutcome:
    name: str
    ok: bool
    text: str                      # what the model receives
    meta: dict[str, Any] = field(default_factory=dict)   # what the trace records


def _fn(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties,
                       "required": required, "additionalProperties": False}}}


TOOL_SCHEMAS: list[dict] = [
    _fn("run_shell",
        "Run a bash command inside the sandbox. Working directory is /workspace. Network is available. "
        "Shell state (cd, exported variables) does not persist between calls; only files on disk do.",
        {"command": {"type": "string", "description": "bash command"},
         "timeout_s": {"type": "integer", "description": "optional timeout in seconds (capped by the harness)"}},
        ["command"]),
    _fn("run_python",
        "Run a Python script inside the sandbox. The code is saved under /workspace/.ssa/scripts/ and executed.",
        {"code": {"type": "string", "description": "complete Python script"},
         "python": {"type": "string", "description": "interpreter, default python3 (e.g. /workspace/venv/bin/python)"},
         "timeout_s": {"type": "integer", "description": "optional timeout in seconds (capped by the harness)"}},
        ["code"]),
    _fn("read_file",
        "Read a text file with line numbers. Page through long files with start_line and max_lines.",
        {"path": {"type": "string", "description": "absolute (/workspace/...) or relative to /workspace"},
         "start_line": {"type": "integer", "description": "1-based, default 1"},
         "max_lines": {"type": "integer", "description": "default 400"}},
        ["path"]),
    _fn("write_file",
        "Create or overwrite a text file inside /workspace (paper/ is read-only).",
        {"path": {"type": "string"}, "content": {"type": "string"}},
        ["path", "content"]),
    _fn("edit_file",
        "Replace exactly one occurrence of old_text with new_text in a file. "
        "If old_text occurs 0 or more than 1 times, nothing is changed.",
        {"path": {"type": "string"}, "old_text": {"type": "string"}, "new_text": {"type": "string"}},
        ["path", "old_text", "new_text"]),
    _fn("list_files",
        "List files and folders under a path (default /workspace) up to a depth (default 2, max 5).",
        {"path": {"type": "string"}, "depth": {"type": "integer"}},
        []),
    MODEL_SELECT_SCHEMA,
]


class ToolRegistry:
    def __init__(
        self,
        workspace: Path | str,
        sandbox: Sandbox | None,
        logger: TraceLogger,
        default_timeout_s: int = 900,
        max_timeout_s: int = 900,
        model_output_chars: int = 20000,
        read_max_lines: int = 400,
        write_max_bytes: int = 1_000_000,
        list_max_entries: int = 500,
        preselection_timeout_cap_s: int = 900,
        output_dir: Path | str | None = None,
        run_state: dict[str, Any] | None = None,
        serving_routes: dict[str, Any] | None = None,
        target_model_override: str | None = None,
        on_target_selected: Any = None,
        catalog_check: Any = None,
        target_followup: Any = None,
        timer: Any = None,
        ask: Any = input,
        print_fn: Any = print,
    ) -> None:
        self.ws = Path(workspace).resolve()
        self.sandbox = sandbox
        self.logger = logger
        self.default_timeout_s = default_timeout_s
        self.max_timeout_s = max_timeout_s
        self.model_output_chars = model_output_chars
        self.read_max_lines = read_max_lines
        self.write_max_bytes = write_max_bytes
        self.list_max_entries = list_max_entries
        self.preselection_timeout_cap_s = preselection_timeout_cap_s
        self.output_dir = Path(output_dir) if output_dir else None
        self.run_state = run_state if run_state is not None else {}
        self.serving_routes = dict(serving_routes or {})
        self.target_model_override = target_model_override
        self.on_target_selected = on_target_selected
        self.catalog_check = catalog_check
        self.target_followup = target_followup
        self.timer = timer
        self.ask = ask
        self.print_fn = print_fn
        if self.output_dir:
            self.output_dir.mkdir(parents=True, exist_ok=True)
        self.calls = 0
        self._handlers = {
            "run_shell": self._run_shell, "run_python": self._run_python,
            "read_file": self._read_file, "write_file": self._write_file,
            "edit_file": self._edit_file, "list_files": self._list_files,
            "select_target_model": self._select_target_model,
        }
        self._params = {s["function"]["name"]: s["function"]["parameters"] for s in TOOL_SCHEMAS}
        assert set(self._handlers) == set(self._params), "schemas and handlers out of sync"

    # ------------------------------------------------------------ public
    @property
    def schemas(self) -> list[dict]:
        return TOOL_SCHEMAS

    def set_max_timeout(self, seconds: int) -> None:
        """Raised by the agent loop only for the user-approved full run."""
        self.max_timeout_s = int(seconds)
        self.logger.log("tool_timeout_cap", {"max_timeout_s": self.max_timeout_s})

    def call(self, name: str, arguments: str | dict | None, call_id: str | None = None) -> ToolOutcome:
        self.calls += 1
        call_id = call_id or f"local-{uuid.uuid4().hex[:8]}"
        self.logger.log("tool_call", {"id": call_id, "n": self.calls, "name": name, "arguments": arguments})
        try:
            if name not in self._handlers:
                raise ToolError(f"unknown tool '{name}'. Available: {sorted(self._handlers)}")
            if isinstance(arguments, str):
                args = json.loads(arguments.strip() or "{}")
            else:
                args = arguments or {}
            outcome = self._handlers[name](**self._validate(name, args))
        except json.JSONDecodeError as exc:
            outcome = ToolOutcome(name, False, f"ERROR: arguments are not valid JSON ({exc})")
        except ToolError as exc:
            outcome = ToolOutcome(name, False, f"ERROR: {exc}")
        except Exception as exc:  # noqa: BLE001 - never crash the run on a tool bug
            self.logger.error("tools", f"internal failure in {name}", exception=repr(exc))
            outcome = ToolOutcome(name, False, f"ERROR: internal tool failure ({type(exc).__name__}: {exc})")
        self.logger.log("tool_result", {"id": call_id, "n": self.calls, "name": name, "ok": outcome.ok,
                                        "text": outcome.text, **outcome.meta})
        return outcome

    # ------------------------------------------------------------ validation and paths
    def _validate(self, name: str, args: Any) -> dict[str, Any]:
        if not isinstance(args, dict):
            raise ToolError("arguments must be a JSON object")
        spec = self._params[name]
        props = spec["properties"]
        unknown = sorted(set(args) - set(props))
        if unknown:
            raise ToolError(f"unknown argument(s) {unknown}; allowed: {sorted(props)}")
        clean: dict[str, Any] = {}
        for key, val in args.items():
            if val is None:                     # null is treated as omitted
                continue
            typ = props[key]["type"]
            if typ == "integer":
                if isinstance(val, str) and val.strip().lstrip("-").isdigit():
                    val = int(val)
                elif isinstance(val, float) and val.is_integer():
                    val = int(val)
                if isinstance(val, bool) or not isinstance(val, int):
                    raise ToolError(f"'{key}' must be an integer")
            elif typ == "string" and not isinstance(val, str):
                raise ToolError(f"'{key}' must be a string")
            clean[key] = val
        missing = [k for k in spec["required"] if k not in clean]
        if missing:
            raise ToolError(f"missing required argument(s) {missing}")
        return clean

    def resolve(self, path: str, for_write: bool = False) -> Path:
        if not path or not path.strip():
            raise ToolError("path is empty")
        p = PurePosixPath(path.strip())
        if p.is_absolute():
            try:
                rel = p.relative_to(WS_IN_SANDBOX)
            except ValueError:
                raise ToolError(f"path must be inside {WS_IN_SANDBOX}: {path}") from None
        else:
            rel = p
        host = (self.ws / rel).resolve()          # follows symlinks, then checks containment
        if host != self.ws and self.ws not in host.parents:
            raise ToolError(f"path escapes the workspace: {path}")
        if for_write:
            parts = host.relative_to(self.ws).parts
            if parts and parts[0] in READ_ONLY_DIRS:
                raise ToolError(f"{parts[0]}/ is read-only")
            if host.is_dir():
                raise ToolError(f"path is a directory: {path}")
        return host

    def _display(self, host: Path) -> str:
        rel = host.relative_to(self.ws).as_posix()
        return WS_IN_SANDBOX if rel == "." else f"{WS_IN_SANDBOX}/{rel}"

    # ------------------------------------------------------------ sandbox tools
    def _timeout(self, requested: int | None) -> tuple[int, bool]:
        t = self.default_timeout_s if requested is None else max(1, requested)
        return min(t, self.max_timeout_s), t > self.max_timeout_s

    def _exec(self, name: str, command: str, timeout_s: int | None) -> ToolOutcome:
        if self.sandbox is None:
            raise ToolError("sandbox not available")
        timeout, capped = self._timeout(timeout_s)
        r: ExecResult = self.sandbox.run(command, timeout_s=timeout)
        meta: dict[str, Any] = {"command": command, "exit_code": r.exit_code, "timed_out": r.timed_out,
                                "duration_s": r.duration_s, "timeout_s": timeout, "timeout_capped": capped}
        for stream in ("stdout", "stderr"):
            full = getattr(r, stream)
            meta[f"{stream}_chars"] = len(full)
            meta[stream] = clip(full, self.model_output_chars)
            if self.output_dir and full:
                saved = self.logger.redact(full)
                f = self.output_dir / f"{self.calls:04d}_{name}.{stream}"
                f.write_text(saved, encoding="utf-8")
                meta[f"{stream}_file"] = str(f)
                meta[f"{stream}_sha256"] = hashlib.sha256(saved.encode("utf-8")).hexdigest()

        status = (f"TIMED OUT after {timeout}s (process killed)" if r.timed_out
                  else f"exit_code: {r.exit_code}")
        parts = [f"{status}  [{r.duration_s}s]"]
        if capped:
            parts.append(f"note: requested timeout was capped to {timeout}s")
        parts.append("--- stdout ---\n" + (clip(r.stdout, self.model_output_chars) or "(empty)"))
        parts.append("--- stderr ---\n" + (clip(r.stderr, self.model_output_chars // 2) or "(empty)"))
        ok = (not r.timed_out) and r.exit_code == 0
        return ToolOutcome(name, ok, "\n".join(parts), meta)

    def _run_shell(self, command: str, timeout_s: int | None = None) -> ToolOutcome:
        if not command.strip():
            raise ToolError("command is empty")
        requested = self.default_timeout_s if timeout_s is None else max(1, timeout_s)
        if not self.run_state.get("target_model") and requested > self.preselection_timeout_cap_s:
            message = "Call select_target_model before running long commands."
            self.logger.error("gate", message, tool="run_shell", requested_timeout_s=requested,
                              default_timeout_s=self.preselection_timeout_cap_s)
            raise ToolError(message)
        return self._exec("run_shell", command, timeout_s)

    def _select_target_model(self, candidates: list[dict[str, Any]]) -> ToolOutcome:
        if not isinstance(candidates, list) or any(not isinstance(c, dict) for c in candidates):
            raise ToolError("candidates must be a list of model objects")
        already_selected = bool(self.run_state.get("target_model"))
        text = select_target_model(
            candidates, self.run_state, self.logger,
            routes=self.serving_routes, override=self.target_model_override,
            timer=self.timer, catalog_check=self.catalog_check,
            followup=self.target_followup,
            ask=self.ask, out=self.print_fn,
        )
        if self.on_target_selected and not already_selected and self.run_state.get("target_model"):
            self.on_target_selected(self.run_state["target_model"])
        if self.timer:
            self.run_state["paused_s"] = self.timer.paused_s
        return ToolOutcome("select_target_model", True, text,
                           {"target_model": self.run_state.get("target_model")})

    def _run_python(self, code: str, python: str = "python3", timeout_s: int | None = None) -> ToolOutcome:
        scripts = self.ws / ".ssa" / "scripts"
        scripts.mkdir(parents=True, exist_ok=True)
        fname = f"script_{self.calls:04d}.py"
        (scripts / fname).write_text(code, encoding="utf-8")
        cmd = f"{shlex.quote(python)} {WS_IN_SANDBOX}/.ssa/scripts/{fname}"
        out = self._exec("run_python", cmd, timeout_s)
        out.meta["script"] = f"{WS_IN_SANDBOX}/.ssa/scripts/{fname}"
        return out

    # ------------------------------------------------------------ file tools
    def _read_file(self, path: str, start_line: int = 1, max_lines: int | None = None) -> ToolOutcome:
        host = self.resolve(path)
        if not host.is_file():
            raise ToolError(f"not a file: {path}")
        data = host.read_bytes()
        if b"\x00" in data[:8192]:
            raise ToolError("binary file; for the paper read /workspace/paper/paper.txt, otherwise use run_shell")
        lines = data.decode("utf-8", "replace").splitlines()
        total = len(lines)
        shown = self._display(host)
        if total == 0:
            return ToolOutcome("read_file", True, f"{shown}: file is empty", {"path": shown, "lines": 0})
        start = max(1, start_line)
        if start > total:
            raise ToolError(f"start_line {start} is beyond the end of the file ({total} lines)")
        n = min(max(1, max_lines or self.read_max_lines), READ_HARD_CAP)
        end = min(total, start + n - 1)

        def cut(line: str) -> str:
            return line if len(line) <= MAX_LINE_CHARS else (
                line[:MAX_LINE_CHARS] + f" ...[{len(line) - MAX_LINE_CHARS} more chars]")

        body = "\n".join(f"{i}| {cut(l)}" for i, l in enumerate(lines[start - 1:end], start))
        text = f"{shown}  lines {start}-{end} of {total}\n{body}"
        if end < total:
            text += f"\n[more lines: call read_file with start_line={end + 1}]"
        return ToolOutcome("read_file", True, clip(text, self.model_output_chars),
                           {"path": shown, "start_line": start, "end_line": end, "total_lines": total})

    def _write_file(self, path: str, content: str) -> ToolOutcome:
        host = self.resolve(path, for_write=True)
        data = content.encode("utf-8")
        if len(data) > self.write_max_bytes:
            raise ToolError(f"content too large ({len(data)} bytes > {self.write_max_bytes})")
        host.parent.mkdir(parents=True, exist_ok=True)
        existed = host.exists()
        host.write_bytes(data)
        shown = self._display(host)
        return ToolOutcome("write_file", True,
                           f"{'overwrote' if existed else 'created'} {shown} ({len(data)} bytes)",
                           {"path": shown, "bytes": len(data), "overwrote": existed,
                            "sha256": hashlib.sha256(data).hexdigest()})

    def _edit_file(self, path: str, old_text: str, new_text: str) -> ToolOutcome:
        host = self.resolve(path, for_write=True)
        if not host.is_file():
            raise ToolError(f"not a file: {path}")
        if old_text == "":
            raise ToolError("old_text is empty")
        text = host.read_text(encoding="utf-8")
        count = text.count(old_text)
        if count == 0:
            raise ToolError("old_text not found; nothing changed (check whitespace and indentation)")
        if count > 1:
            raise ToolError(f"old_text found {count} times; include more surrounding context")
        host.write_text(text.replace(old_text, new_text, 1), encoding="utf-8")
        shown = self._display(host)
        line = text[: text.index(old_text)].count("\n") + 1
        return ToolOutcome("edit_file", True, f"edited {shown} at line {line}",
                           {"path": shown, "line": line, "old_text": old_text, "new_text": new_text})

    def _list_files(self, path: str = WS_IN_SANDBOX, depth: int = 2) -> ToolOutcome:
        root = self.resolve(path)
        if not root.is_dir():
            raise ToolError(f"not a directory: {path}")
        depth = min(max(1, depth), 5)
        out: list[str] = []
        truncated = False

        def walk(d: Path, level: int) -> None:
            nonlocal truncated
            for e in sorted(d.iterdir(), key=lambda p: (not p.is_dir(), p.name)):
                if len(out) >= self.list_max_entries:
                    truncated = True
                    return
                rel = e.relative_to(root).as_posix()
                if e.is_symlink():
                    out.append(f"{rel}  (symlink, not followed)")
                elif e.is_dir():
                    if e.name in SKIP_DIRS:
                        out.append(f"{rel}/  (skipped)")
                        continue
                    out.append(f"{rel}/")
                    if level < depth:
                        walk(e, level + 1)
                else:
                    out.append(f"{rel}  ({e.stat().st_size} B)")

        walk(root, 1)
        shown = self._display(root)
        text = f"{shown}  (depth {depth})\n" + ("\n".join(out) or "(empty)")
        if truncated:
            text += f"\n[truncated at {self.list_max_entries} entries; list a subfolder]"
        return ToolOutcome("list_files", True, clip(text, self.model_output_chars),
                           {"path": shown, "entries": len(out), "truncated": truncated})
