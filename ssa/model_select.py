"""Researcher checkpoint: the agent proposes candidate models, the user picks one."""
import re
import time

TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "select_target_model",
        "description": (
            "Call this ONCE, after reading the paper and before running any evaluation. "
            "List every model whose results the paper reports. The user picks the target; "
            "you must then reproduce only that model's reported result."),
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


def _clean(name: str) -> str:
    # strip footnote markers and collapse whitespace/line breaks
    return re.sub(r"\s+", " ", name.replace("\u2217", "").replace("*", "")).strip()


def select_target_model(candidates, state, log_checkpoint, ask=input, out=print):
    """state: per-run dict; log_checkpoint: writes a 'checkpoint' trace record."""
    if state.get("target_model"):
        return f"Target already selected: {state['target_model']['model']}. Do not change it."

    seen, options = set(), []
    for c in candidates:
        key = (_clean(c["model"]).lower(), c.get("source", ""))
        if key[0] and key not in seen:
            seen.add(key)
            options.append({"model": _clean(c["model"]),
                            "source": c.get("source", ""),
                            "reported_value": c.get("reported_value", "")})

    paused_at = time.monotonic()
    out(f"\n── Target model selection (agent found {len(options)} candidates) ──")
    for i, o in enumerate(options, 1):
        out(f"  {i:>3}. {o['model']:<40} {o['source']:<12} {o['reported_value']}")
    out("    m. model not listed (type name)")

    while True:
        ans = ask(f"Select target model [1-{len(options)} / m]: ").strip().lower()
        if ans == "m":
            choice = {"model": ask("Model name: ").strip(), "source": "user-entered",
                      "reported_value": ""}
            break
        if ans.isdigit() and 1 <= int(ans) <= len(options):
            choice = options[int(ans) - 1]
            break
        out("  invalid input, try again")

    state["paused_s"] = state.get("paused_s", 0.0) + (time.monotonic() - paused_at)
    state["target_model"] = choice
    log_checkpoint(name="target_model", question="Select target model",
                   answer=choice, n_candidates=len(options),
                   options=options, source="user")
    val = f", {choice['reported_value']}" if choice["reported_value"] else ""
    return (f"User selected: {choice['model']} ({choice['source']}{val}). "
            f"Reproduce only this model's reported result.")
