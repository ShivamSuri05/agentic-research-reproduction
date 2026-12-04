"""MAS architecture parameters, loaded from mas/mas_config.yaml."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

ROLES = ("planner", "coder", "evaluator", "orchestrator")


@dataclass(frozen=True)
class MasParams:
    orchestrator_mode: str
    turn_caps: dict[str, int]
    reserve_steps: int
    reserve_active_s: float
    max_revision_cycles: int
    max_replans: int
    missed_terminal_nudges: int
    max_message_chars: int
    max_instruction_chars: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_params(raw: dict[str, Any]) -> MasParams:
    m = (raw or {}).get("mas") or {}
    caps = dict(m.get("turn_caps") or {})
    missing = [r for r in ROLES if r not in caps]
    if missing:
        raise ValueError(f"mas.turn_caps missing roles: {missing}")
    reserve = m.get("reserve_for_evaluation") or {}
    p = MasParams(
        orchestrator_mode=str(m.get("orchestrator_mode", "llm")),
        turn_caps={r: int(caps[r]) for r in ROLES},
        reserve_steps=int(reserve.get("steps", 0)),
        reserve_active_s=float(reserve.get("active_s", 0)),
        max_revision_cycles=int(m.get("max_revision_cycles", 0)),
        max_replans=int(m.get("max_replans", 0)),
        missed_terminal_nudges=int(m.get("missed_terminal_nudges", 0)),
        max_message_chars=int(m.get("max_message_chars", 12000)),
        max_instruction_chars=int(m.get("max_instruction_chars", 1500)),
    )
    if p.orchestrator_mode != "llm":
        raise ValueError("only orchestrator_mode 'llm' is implemented")
    if min(p.turn_caps.values()) < 1 or min(p.reserve_steps, p.max_revision_cycles, p.max_replans,
                                            p.missed_terminal_nudges) < 0:
        raise ValueError("MAS parameters out of range")
    return p


def load_params(path: Path | str) -> tuple[MasParams, str]:
    """Return (params, raw file text); the text is hashed and copied into the run folder."""
    text = Path(path).read_text(encoding="utf-8")
    return parse_params(yaml.safe_load(text)), text
