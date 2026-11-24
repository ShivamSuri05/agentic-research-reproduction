"""Result contract: what the agent writes to /workspace/.ssa/result.json.

The file is the agent's claim. The evaluator checks it, but it scores only
from raw outputs that it re-scores itself.
"""
from __future__ import annotations

import math
from pathlib import PurePosixPath
from typing import Any

SCHEMA_VERSION = "1"
RESULT_RELPATH = ".ssa/result.json"   # relative to the workspace root (/workspace)


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def validate_result(obj: Any) -> list[str]:
    """Return a list of problems; an empty list means the file is valid."""
    if not isinstance(obj, dict):
        return ["result must be a JSON object"]
    errors: list[str] = []
    top = {"schema_version": str, "paper_id": str, "target": dict,
           "reproduced": dict, "raw_outputs": list, "scoring_command": str}
    for key, typ in top.items():
        if key not in obj:
            errors.append(f"missing field '{key}'")
        elif not isinstance(obj[key], typ):
            errors.append(f"'{key}' must be {typ.__name__}")
    if errors:
        return errors
    if obj["schema_version"] != SCHEMA_VERSION:
        errors.append(f"schema_version must be '{SCHEMA_VERSION}'")

    t = obj["target"]
    for k in ("metric", "condition", "table_ref"):
        if not isinstance(t.get(k), str) or not t[k].strip():
            errors.append(f"target.{k} must be a non-empty string")
    if not _is_num(t.get("paper_value")):
        errors.append("target.paper_value must be a finite number")

    r = obj["reproduced"]
    for k in ("metric", "command", "output_file"):
        if not isinstance(r.get(k), str) or not r[k].strip():
            errors.append(f"reproduced.{k} must be a non-empty string")
    if not _is_num(r.get("value")):
        errors.append("reproduced.value must be a finite number")

    for i, p in enumerate(obj["raw_outputs"]):
        if not isinstance(p, str) or not p or PurePosixPath(p).is_absolute() \
                or ".." in PurePosixPath(p).parts:
            errors.append(f"raw_outputs[{i}] must be a relative path inside repo/")
    return errors
