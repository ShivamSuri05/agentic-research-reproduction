"""Live, one-line-per-event terminal progress, driven by trace events (no extra state in the loop)."""
from __future__ import annotations

import json
import threading
import time
from typing import Any, Callable


def _dur(seconds: float) -> str:
    s = int(seconds)
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m{s % 60:02d}s"
    return f"{s // 3600}h{(s % 3600) // 60:02d}m"


def _short(text: Any, limit: int = 100) -> str:
    one = " ".join(str(text or "").split())
    return one if len(one) <= limit else one[: limit - 3] + "..."


def _tool_summary(name: str, args: Any) -> str:
    if not isinstance(args, dict):
        try:
            args = json.loads(args or "{}")
        except (TypeError, ValueError):
            return _short(args)
        if not isinstance(args, dict):
            return _short(args)
    if name == "run_shell":
        return _short(args.get("command"))
    if name == "run_python":
        code = str(args.get("code") or "")
        first = next((ln for ln in code.splitlines() if ln.strip() and not ln.lstrip().startswith("#")), "")
        return f"{len(code.splitlines())}-line script: {_short(first, 70)}"
    if name in ("read_file", "write_file", "edit_file", "list_files"):
        return _short(args.get("path") or ".")
    if name == "select_target_model":
        return f"{len(args.get('candidates') or [])} candidate models (your choice is needed)"
    return _short(args)


class ProgressReporter:
    """TraceLogger listener that prints what the agent is doing right now."""

    EXEC_TOOLS = ("run_shell", "run_python")

    def __init__(self, print_fn: Callable[..., None] = print, *, timer: Any = None,
                 heartbeat_s: float = 30.0, clock: Callable[[], float] = time.monotonic) -> None:
        self.print = print_fn
        self.timer = timer
        self.heartbeat_s = heartbeat_s
        self.clock = clock
        self.max_steps: int | None = None
        self.step = 0
        self.role: str | None = None
        self.cost = 0.0
        self._started = clock()
        self._last_usage: dict[str, Any] = {}
        self._hb_stop: threading.Event | None = None

    # ---------------------------------------------------------------- helpers
    def _elapsed(self) -> float:
        return self.timer.active_elapsed if self.timer is not None else self.clock() - self._started

    def _prefix(self) -> str:
        steps = f"{self.step}/{self.max_steps}" if self.max_steps else str(self.step)
        who = f" | {self.role}" if self.role else ""
        return f"[step {steps} | {_dur(self._elapsed())} | ${self.cost:.3f}{who}]"

    def _start_heartbeat(self, name: str) -> None:
        self._stop_heartbeat()
        stop = threading.Event()
        started = self.clock()

        def beat() -> None:
            while not stop.wait(self.heartbeat_s):
                self.print(f"      ... still running {name} ({_dur(self.clock() - started)})", flush=True)

        self._hb_stop = stop
        threading.Thread(target=beat, daemon=True).start()

    def _stop_heartbeat(self) -> None:
        if self._hb_stop is not None:
            self._hb_stop.set()
            self._hb_stop = None

    # ---------------------------------------------------------------- listener
    def __call__(self, event: str, p: dict[str, Any]) -> None:
        handler = getattr(self, f"_on_{event}", None)
        if handler:
            handler(p)

    def _on_agent_start(self, p: dict[str, Any]) -> None:
        self.max_steps = (p.get("limits") or {}).get("max_steps")
        self._started = self.clock()
        self.print(f"agent started (max {self.max_steps} steps)", flush=True)

    def _on_agent_step(self, p: dict[str, Any]) -> None:
        self.step = int(p.get("step") or self.step + 1)
        self.role = p.get("role")
        self.print(f"{self._prefix()} thinking ...", flush=True)

    def _on_mas_handoff(self, p: dict[str, Any]) -> None:
        self.print(f"      hand-off: {p.get('from')} -> {p.get('to') or 'end'} "
                   f"({p.get('decision')}: {_short(p.get('reason'), 80)})", flush=True)

    def _on_mas_guard(self, p: dict[str, Any]) -> None:
        self.print(f"      guard [{p.get('rule')}] {p.get('role')}: {_short(p.get('detail'), 100)}", flush=True)

    def _on_mas_turn_end(self, p: dict[str, Any]) -> None:
        self.print(f"      turn {p.get('turn')} ({p.get('role')}) ended: {p.get('end_reason')} "
                   f"after {p.get('steps')} steps, ${float(p.get('cost_usd') or 0):.4f}", flush=True)

    def _on_agent_llm_usage(self, p: dict[str, Any]) -> None:
        self._last_usage = p
        self.cost += float(p.get("cost_usd") or 0.0)

    def _on_llm_response(self, p: dict[str, Any]) -> None:
        u = self._last_usage
        n_calls = len(p.get("tool_calls") or [])
        what = f"{n_calls} tool call(s)" if n_calls else "final answer"
        cost = u.get("cost_usd")
        self.print(f"      LLM replied in {float(p.get('latency_s') or 0):.1f}s: {what} | "
                   f"{u.get('prompt_tokens', 0)} in / {u.get('completion_tokens', 0)} out tok"
                   + (f" | ${cost:.4f}" if cost is not None else ""), flush=True)
        self._last_usage = {}

    def _on_llm_retry(self, p: dict[str, Any]) -> None:
        self.print(f"      retry {p.get('attempt')} ({p.get('request') or 'agent LLM'}): "
                   f"{_short(p.get('reason'), 80)} - waiting {float(p.get('sleep_s') or 0):.0f}s", flush=True)

    def _on_tool_call(self, p: dict[str, Any]) -> None:
        name = str(p.get("name"))
        self.print(f"{self._prefix()} -> {name}: {_tool_summary(name, p.get('arguments'))}", flush=True)
        if name in self.EXEC_TOOLS:
            self._start_heartbeat(name)

    def _on_tool_result(self, p: dict[str, Any]) -> None:
        self._stop_heartbeat()
        name = p.get("name")
        if name in self.EXEC_TOOLS and "exit_code" in p:
            status = "TIMED OUT" if p.get("timed_out") else f"exit {p.get('exit_code')}"
            self.print(f"      done: {status} ({float(p.get('duration_s') or 0):.1f}s)", flush=True)
        elif not p.get("ok"):
            self.print(f"      error: {_short(p.get('text'), 120)}", flush=True)
        elif name == "select_target_model":
            chosen = (p.get("target_model") or {}).get("model")
            self.print(f"      target model: {chosen}", flush=True)
        else:
            self.print("      done", flush=True)

    def _on_error(self, p: dict[str, Any]) -> None:
        self.print(f"      ! {p.get('where')}: {_short(p.get('message'), 120)}", flush=True)

    def _on_agent_end(self, p: dict[str, Any]) -> None:
        self._stop_heartbeat()
        self.print(f"agent stopped: {p.get('stop_reason')} after {p.get('steps')} steps, "
                   f"{p.get('tool_calls')} tool calls, {_dur(self._elapsed())} active, "
                   f"${self.cost:.3f} agent LLM", flush=True)

    def _on_verdict(self, p: dict[str, Any]) -> None:
        self.print(f"evaluation: {p.get('status')} (recomputed {p.get('recomputed_value')}, "
                   f"paper {p.get('paper_value')})", flush=True)
