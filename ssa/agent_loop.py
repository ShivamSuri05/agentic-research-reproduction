"""Generic single-agent loop. Works for any paper: no paper-specific logic."""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any, Callable

from .cost_meter import CostMeter
from .llm_client import LLMError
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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Checkpoints:
    """Designed human checkpoints, asked only before the run starts."""

    def __init__(self, logger: TraceLogger, mode: str = "scripted",
                 answers: dict[str, str] | None = None,
                 input_fn: Callable[[str], str] = input) -> None:
        if mode not in ("scripted", "interactive"):
            raise ValueError("checkpoint mode must be 'scripted' or 'interactive'")
        self.logger = logger
        self.mode = mode
        self.answers = dict(answers or {})
        self.input_fn = input_fn

    def ask(self, name: str, question: str, default: str = "yes") -> str:
        if self.mode == "interactive":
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


def run_agent(*, llm: Any, tools: ToolRegistry, logger: TraceLogger, task_card: str,
              limits: LoopLimits, meter: CostMeter | None = None,
              clock: Callable[[], float] = time.monotonic) -> LoopOutcome:
    out = LoopOutcome()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task_card},
    ]
    logger.log("agent_start", {"limits": asdict(limits),
                               "tools": [s["function"]["name"] for s in tools.schemas]})
    t0 = clock()

    while True:
        out.elapsed_s = round(clock() - t0, 3)
        if out.steps >= limits.max_steps:
            out.stop_reason = "max_steps"
            break
        if out.elapsed_s > limits.wall_clock_s:
            out.stop_reason = "wall_clock"
            break
        if meter is not None and meter.agent_cost_from_calls() >= limits.max_agent_cost_usd:
            out.stop_reason = "cost_limit"
            break

        out.steps += 1
        logger.log("agent_step", {"step": out.steps, "tool_calls_so_far": out.tool_calls})
        try:
            resp = llm.chat(messages, tools=tools.schemas, tool_choice="auto", phase="agent")
        except LLMError as exc:
            out.stop_reason = "llm_error"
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

    out.elapsed_s = round(clock() - t0, 3)
    out.result_written = (tools.ws / RESULT_RELPATH).is_file()
    logger.log("agent_end", out.to_dict())
    return out
