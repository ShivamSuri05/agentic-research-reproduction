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
            "reproduce only that model's reported result. If a model is available on OpenRouter, "
            "give its exact OpenRouter model id in openrouter_id. Only give an id whose version "
            "matches the paper's model exactly."),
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
                            "openrouter_id": {"type": "string"},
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


def model_key(name: Any) -> str:
    """Lower-case alphanumerics only, so 'GPT-3.5-Turbo (16K)' == 'gpt-3.5-turbo-16k'.

    Version digits are kept, so '...-0613' never matches the undated name.
    """
    return re.sub(r"[^0-9a-z]+", "", clean_model_name(str(name)).casefold())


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
        option = {"model": model, "source": source, "reported_value": reported_value}
        openrouter_id = str(candidate.get("openrouter_id") or "").strip()
        if openrouter_id:
            option["openrouter_id"] = openrouter_id
        options.append(option)
    return options


def _route_for(model: str, routes: dict[str, Any] | None) -> str | None:
    target = clean_model_name(model).casefold()
    for name, route in (routes or {}).items():
        if clean_model_name(name).casefold() == target:
            if isinstance(route, dict):
                return str(route.get("text") or "") or None
            return str(route)
    return None


def _line(option: dict[str, str]) -> str:
    return f"{option['model']:<28} {option['source']:<12} {option['reported_value']:<14}"


def _display(options: list[dict[str, str]], report: dict[str, Any] | None,
             out: Callable[..., None]) -> tuple[list[int], int | None]:
    """Print the numbered list. Returns (option indices in display order, K or None if unchecked)."""
    n = len(options)
    if report is None:
        out(f"\n── Target model selection (agent found {n} candidates) ──")
        for pos, option in enumerate(options, 1):
            out(f"  {pos:>3}. {_line(option)}")
        return list(range(n)), None
    if not report.get("ok"):
        out(f"\n── Target model selection: {n} models found in the paper ──")
        out("  OpenRouter availability check failed")
        for pos, option in enumerate(options, 1):
            out(f"  {pos:>3}. {_line(option)}")
        return list(range(n)), None
    rows = report["candidates"]
    avail = [i for i in range(n) if rows[i]["available"]]
    rest = [i for i in range(n) if not rows[i]["available"]]
    k = len(avail)
    out(f"\n── Target model selection: {n} models found in the paper, {k} available on OpenRouter ──")
    if avail:
        out(f"  {report.get('note', '')}")
        out("Available on OpenRouter (estimated cost for one full run):")
        for pos, i in enumerate(avail, 1):
            est = rows[i]["estimate"]
            out(f"  {pos:>3}. {_line(options[i])} -> {rows[i]['openrouter_id']:<34} "
                f"{est['display'] if est else 'price n/a'}")
    if rest:
        out("Not on OpenRouter (selectable, no cost estimate):")
        for pos, i in enumerate(rest, k + 1):
            tag = (f"[agent id not found: {rows[i]['openrouter_id']}]"
                   if rows[i]["match_type"] == "agent_unverified" else "[not on OpenRouter]")
            out(f"  {pos:>3}. {_line(options[i])} {tag}")
    return avail + rest, k


def _availability(row: dict[str, Any] | None) -> dict[str, Any]:
    if row is None:
        return {"openrouter_id": None, "match_type": "unknown", "available": None, "est_cost_usd": None}
    est = row.get("estimate")
    return {"openrouter_id": row.get("openrouter_id"), "match_type": row.get("match_type"),
            "available": row.get("available"), "est_cost_usd": est["usd"] if est else None}


def _paused(timer: Any, state: dict[str, Any], fn: Callable[[], Any]) -> Any:
    if timer:
        with timer.pause():
            result = fn()
        state["paused_s"] = timer.paused_s
        return result
    paused_at = time.monotonic()
    result = fn()
    state["paused_s"] = state.get("paused_s", 0.0) + (time.monotonic() - paused_at)
    return result


def select_target_model(
    candidates: list[dict[str, Any]],
    state: dict[str, Any],
    logger: Any,
    *,
    routes: dict[str, Any] | None = None,
    override: str | None = None,
    timer: Any = None,
    catalog_check: Callable[[list[dict[str, str]]], dict[str, Any]] | None = None,
    followup: Callable[..., dict[str, Any]] | None = None,
    ask: Callable[[str], str] = input,
    out: Callable[..., None] = print,
) -> str:
    """Prompt once, or resolve a CLI override, and persist the choice in per-run state.

    The returned text goes to the agent; availability and prices are logged, never returned.
    `followup(choice, catalog_row, ask, out)` asks the condition/scope questions
    (ssa/target_spec.py) inside the same paused interval.
    """
    if state.get("target_model"):
        return f"Target already selected: {state['target_model']['model']}. Do not change it."

    options = clean_candidates(candidates)
    if override is not None:
        requested = clean_model_name(override)
        if not requested:
            raise ValueError("--target-model must not be empty")

    def select() -> tuple[dict[str, Any], dict[str, Any] | None, list[int], int | None,
                          dict[str, Any] | None, str]:
        if catalog_check:
            out("checking OpenRouter model availability and prices ...")
        report = catalog_check(options) if catalog_check else None
        if override is not None:
            order, k = _display(options, report, lambda *_: None)
            idx = next((i for i, o in enumerate(options)
                        if o["model"].casefold() == requested.casefold()), None)
            if idx is not None:
                row = report["candidates"][idx] if report else None
                return dict(options[idx]), report, order, k, row, "cli"
            choice = {"model": requested, "source": "cli", "reported_value": ""}
            lookup = getattr(catalog_check, "lookup", None)
            row = lookup(choice) if report and report.get("ok") and lookup else None
            return choice, report, order, k, row, "cli"
        order, k = _display(options, report, out)
        out("    m. model not listed (type name)")
        n = len(options)
        while True:
            ans = ask(f"Select target model [1-{n} / m]: ").strip()
            if ans.casefold() == "m":
                name = clean_model_name(ask("Model name: "))
                if name:
                    return ({"model": name, "source": "user-entered", "reported_value": ""},
                            report, order, k, None, "m")
            elif ans.isdigit() and 1 <= int(ans) <= n:
                pos = int(ans)
                idx = order[pos - 1]
                if k is not None and pos > k:
                    confirm = ask("This model was not verified on OpenRouter. Continue? [y/N] ")
                    if confirm.strip().casefold() not in ("y", "yes"):
                        continue
                row = report["candidates"][idx] if report else None
                return dict(options[idx]), report, order, k, row, "list"
            out("  invalid input, try again")

    def select_all() -> tuple[tuple, dict[str, Any]]:
        picked = select()
        extra = followup(picked[0], picked[4], ask, out) if followup else {}
        return picked, extra

    (choice, report, order, k, row, via), extra = _paused(timer, state, select_all)
    source = "cli" if via == "cli" else "user"
    matched = (any(o["model"].casefold() == choice["model"].casefold() for o in options)
               if via == "cli" else None)

    route = _route_for(extra.get("canonical_model") or choice["model"], routes) \
        or _route_for(choice["model"], routes)
    choice["matched"] = matched if matched is not None else True
    if route:
        choice["serving_route"] = route
    for field in ("canonical_model", "condition", "scope"):
        if field in extra:
            choice[field] = extra[field]
    if catalog_check:
        if report and not report.get("ok") and row is None and via != "m":
            row = {"openrouter_id": None, "match_type": None, "available": None, "estimate": None}
        choice.update(_availability(row))
    state["target_model"] = choice

    payload = {
        "name": "target_model",
        "question": "Select target model",
        "answer": choice,
        "options": options,
        "n_candidates": len(options),
        "chosen": choice,
        "source": source,
        "selection_via": via,
    }
    if matched is not None:
        payload["matched"] = matched
    if report is not None:
        payload["availability"] = {
            "ok": report.get("ok"), "error": report.get("error"),
            "price_snapshot_utc": report.get("fetched_utc"),
            "snapshot_file": report.get("snapshot_file"),
            "cost_estimate_config": report.get("cost_estimate"),
            "k_available": k, "displayed_order": [options[i]["model"] for i in order],
            "candidates": report.get("candidates"),
        }
        payload["chosen_available"] = choice.get("available")
        payload["chosen_price"] = (row or {}).get("price")
        payload["chosen_estimate"] = (row or {}).get("estimate")
    logger.log("checkpoint", payload)
    # Result and scope steps are logged for every paper, also when there was nothing to choose.
    for step in extra.get("checkpoint_steps", []):
        via = step.get("via")
        step_source = ("cli" if via == "cli" else "user" if via in ("list", "other", "user")
                       else "harness")
        logger.log("checkpoint", {**step, "source": step_source})

    value = f", {choice['reported_value']}" if choice.get("reported_value") else ""
    who = "User selected" if source == "user" else "CLI selected"
    text = (f"{who}: {choice['model']} ({choice['source']}{value}). Reproduce only this model's reported result. "
            f"Use the name '{choice['model']}' as the model identifier in output paths and logs.")
    text += extra.get("agent_text", "")
    if route:
        text += f" Serving route (use only this): {route}"
    return text
