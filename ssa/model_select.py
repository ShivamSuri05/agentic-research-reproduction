"""Reusable model-selection checkpoint shared by the single- and multi-agent harnesses."""
from __future__ import annotations

import re
import time
from typing import Any, Callable

TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "select_target_model",
        "description": (
            "Call this ONCE, after reading the paper and repo and BEFORE running any evaluation "
            "or calling any model API. List EVERY model whose results the paper reports, with "
            "where it appears and its reported value. The user will choose the target. Then "
            "reproduce only that model's reported result."),
        "parameters": {
            "type": "object",
            "properties": {
                "candidates": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "model": {"type": "string"},
                            "source": {"type": "string", "description": "e.g. 'Table 3'"},
                            "reported_value": {"type": "string", "description": "e.g. 'RuLES 4.43'"},
                        },
                        "required": ["model", "source"],
                    },
                }
            },
            "required": ["candidates"],
        },
    },
}


def clean_model_name(name: str) -> str:
    """Remove common footnote markers and normalize whitespace without changing model IDs."""
    text = str(name).replace("\u2217", "").replace("*", "").replace("†", "")
    text = re.sub(r"-[ \t]*\r?\n\s*", "-", text)
    return re.sub(r"\s+", " ", text).strip()


def clean_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Normalize candidate fields and deduplicate by normalized model name + source."""
    seen: set[tuple[str, str]] = set()
    options: list[dict[str, str]] = []
    for candidate in candidates:
        model = clean_model_name(candidate.get("model", ""))
        source = re.sub(r"\s+", " ", str(candidate.get("source", ""))).strip()
        reported_value = re.sub(r"\s+", " ", str(candidate.get("reported_value") or "")).strip()
        key = (model.casefold(), source.casefold())
        if not model or key in seen:
            continue
        seen.add(key)
        options.append({"model": model, "source": source, "reported_value": reported_value})
    return options


def _route_for(model: str, routes: dict[str, str] | None) -> str | None:
    target = clean_model_name(model).casefold()
    for name, route in (routes or {}).items():
        if clean_model_name(name).casefold() == target:
            return str(route)
    return None


def _log_selection(logger: Any, options: list[dict[str, str]], choice: dict[str, Any],
                   source: str, matched: bool | None) -> None:
    payload = {
        "name": "target_model",
        "question": "Select target model",
        "answer": choice,
        "options": options,
        "n_candidates": len(options),
        "chosen": choice,
        "source": source,
    }
    if matched is not None:
        payload["matched"] = matched
    logger.log("checkpoint", payload)


def select_target_model(
    candidates: list[dict[str, Any]],
    state: dict[str, Any],
    logger: Any,
    *,
    routes: dict[str, str] | None = None,
    override: str | None = None,
    timer: Any = None,
    ask: Callable[[str], str] = input,
    out: Callable[..., None] = print,
) -> str:
    """Prompt once, or resolve a CLI override, and persist the choice in per-run state."""
    if state.get("target_model"):
        return f"Target already selected: {state['target_model']['model']}. Do not change it."

    options = clean_candidates(candidates)
    if override is not None:
        requested = clean_model_name(override)
        if not requested:
            raise ValueError("--target-model must not be empty")
        choice = next((dict(option) for option in options
                       if option["model"].casefold() == requested.casefold()), None)
        matched = choice is not None
        if choice is None:
            choice = {"model": requested, "source": "cli", "reported_value": ""}
        source = "cli"
    else:
        source = "user"
        matched = None
        def prompt_for_choice() -> dict[str, str]:
            out(f"\n── Target model selection (agent found {len(options)} candidates) ──")
            for i, option in enumerate(options, 1):
                out(f"  {i:>3}. {option['model']:<40} {option['source']:<12} {option['reported_value']}")
            out("    m. model not listed (type name)")
            while True:
                ans = ask(f"Select target model [1-{len(options)} / m]: ").strip()
                if ans.casefold() == "m":
                    name = clean_model_name(ask("Model name: "))
                    if name:
                        return {"model": name, "source": "user-entered", "reported_value": ""}
                elif ans.isdigit() and 1 <= int(ans) <= len(options):
                    return dict(options[int(ans) - 1])
                out("  invalid input, try again")

        if timer:
            with timer.pause():
                choice = prompt_for_choice()
            state["paused_s"] = timer.paused_s
        else:
            paused_at = time.monotonic()
            choice = prompt_for_choice()
            state["paused_s"] = state.get("paused_s", 0.0) + (time.monotonic() - paused_at)

    route = _route_for(choice["model"], routes)
    choice["matched"] = matched if matched is not None else True
    if route:
        choice["serving_route"] = route
    state["target_model"] = choice
    _log_selection(logger, options, choice, source, matched)
    value = f", {choice['reported_value']}" if choice.get("reported_value") else ""
    who = "User selected" if source == "user" else "CLI selected"
    text = (f"{who}: {choice['model']} ({choice['source']}{value}). Reproduce only this model's reported result. "
            f"Use the name '{choice['model']}' as the model identifier in output paths and logs.")
    if route:
        text += f" Serving route (use only this): {route}"
    return text
