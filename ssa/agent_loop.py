"""Generic single-agent loop. Works for any paper: no paper-specific logic."""
from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Any, Callable, Iterator

from .cost_meter import CostMeter
from .llm_client import InfraError, LLMError
from .logger import TraceLogger
from .prompts import SYSTEM_PROMPT
from .result_contract import RESULT_RELPATH
from .tools import ToolRegistry


@dataclass
class LoopLimits:
    max_steps: int = 60
    max_tool_calls: int = 200
    wall_clock_s: float = 7200.0
    max_agent_cost_usd: float = 5.0


class RunTimer:
    """Monotonic total timer whose explicitly paused intervals do not consume active time."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self.started_at = clock()
        self.paused_s = 0.0

    @contextmanager
    def pause(self) -> Iterator[None]:
        start = self._clock()
        try:
            yield
        finally:
            self.paused_s += max(0.0, self._clock() - start)

    @property
    def elapsed(self) -> float:
        return max(0.0, self._clock() - self.started_at)

    @property
    def active_elapsed(self) -> float:
        return max(0.0, self.elapsed - self.paused_s)


@dataclass
class LoopOutcome:
    # completed | max_steps | max_tool_calls | wall_clock | cost_limit | llm_error
    stop_reason: str = "completed"
    steps: int = 0
    tool_calls: int = 0
    result_written: bool = False
    final_text: str = ""
    error: str = ""
    elapsed_s: float = 0.0
    elapsed_active_s: float = 0.0
    paused_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Checkpoints:
    """Designed human checkpoints, asked only before the run starts."""

    def __init__(self, logger: TraceLogger, mode: str = "scripted",
                 answers: dict[str, str] | None = None,
                 input_fn: Callable[[str], str] = input,
                 timer: RunTimer | None = None) -> None:
        if mode not in ("scripted", "interactive"):
            raise ValueError("checkpoint mode must be 'scripted' or 'interactive'")
        self.logger = logger
        self.mode = mode
        self.answers = dict(answers or {})
        self.input_fn = input_fn
        self.timer = timer

    def ask(self, name: str, question: str, default: str = "yes") -> str:
        if self.mode == "interactive":
            if self.timer:
                with self.timer.pause():
                    ans = self.input_fn(f"{question} [{default}]: ").strip() or default
            else:
                ans = self.input_fn(f"{question} [{default}]: ").strip() or default
            source = "user"
        else:
            ans = str(self.answers.get(name, default))
            source = "scripted"
        self.logger.checkpoint(name, question, ans, source=source)
        return ans


def require_proceed(cp: Checkpoints, question: str = "Start the agent run now?") -> None:
    """Default is 'no', so an empty answer never starts a run."""
    ans = cp.ask("proceed", question, default="no")
    if ans.strip().lower() not in ("yes", "y"):
        raise RuntimeError("run not started: checkpoint 'proceed' was not confirmed")


def sync_clock(out: LoopOutcome, timer: RunTimer) -> None:
    out.elapsed_s = round(timer.elapsed, 3)
    out.elapsed_active_s = round(timer.active_elapsed, 3)
    out.paused_s = round(timer.paused_s, 3)


def limit_stop_reason(out: LoopOutcome, limits: LoopLimits, meter: CostMeter | None) -> str | None:
    """Stop reason if a run-level limit is hit before the next LLM call (shared by SA and MAS)."""
    if out.steps >= limits.max_steps:
        return "max_steps"
    if out.elapsed_active_s > limits.wall_clock_s:
        return "wall_clock"
    if meter is not None and meter.agent_cost_from_calls() >= limits.max_agent_cost_usd:
        return "cost_limit"
    return None


def llm_failure_reason(exc: LLMError) -> str:
    return "infra_error" if isinstance(exc, InfraError) else "llm_error"


def run_agent(*, llm: Any, tools: ToolRegistry, logger: TraceLogger, task_card: str,
              limits: LoopLimits, meter: CostMeter | None = None,
              clock: Callable[[], float] = time.monotonic,
              timer: RunTimer | None = None) -> LoopOutcome:
    out = LoopOutcome()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task_card},
    ]
    logger.log("agent_start", {"limits": asdict(limits),
                               "tools": [s["function"]["name"] for s in tools.schemas]})
    timer = timer or RunTimer(clock)

    while True:
        sync_clock(out, timer)
        reason = limit_stop_reason(out, limits, meter)
        if reason:
            out.stop_reason = reason
            break

        out.steps += 1
        logger.log("agent_step", {"step": out.steps, "tool_calls_so_far": out.tool_calls})
        try:
            resp = llm.chat(messages, tools=tools.schemas, tool_choice="auto", phase="agent")
        except LLMError as exc:             # InfraError is a subclass
            out.stop_reason = llm_failure_reason(exc)
            out.error = str(exc)
            break

        msg = resp["choices"][0]["message"]
        content = msg.get("content") or ""
        calls = msg.get("tool_calls") or []
        assistant: dict[str, Any] = {"role": "assistant", "content": content}
        if calls:
            assistant["tool_calls"] = calls
        messages.append(assistant)

        if not calls:                       # agent declared it is finished
            out.final_text = content
            out.stop_reason = "completed"
            break

        for i, c in enumerate(calls):
            if out.tool_calls >= limits.max_tool_calls:
                out.stop_reason = "max_tool_calls"
                break
            fn = c.get("function") or {}
            cid = c.get("id") or f"call_{out.steps}_{i}"
            res = tools.call(str(fn.get("name", "")), fn.get("arguments"), call_id=cid)
            out.tool_calls += 1
            messages.append({"role": "tool", "tool_call_id": cid, "content": res.text})
        if out.stop_reason == "max_tool_calls":
            break

    sync_clock(out, timer)
    out.result_written = (tools.ws / RESULT_RELPATH).is_file()
    logger.log("agent_end", out.to_dict())
    return out
