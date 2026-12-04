"""Builds the multi-agent Arm that plugs into ssa.orchestrator.run_once."""
from __future__ import annotations

import hashlib
from pathlib import Path

from ssa.agent_loop import LoopOutcome
from ssa.orchestrator import Arm, ArmContext

from .engine import MasEngine
from .params import ROLES, load_params
from .prompts import SYSTEM_PROMPTS

CONFIG_NAME = "mas_config.yaml"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_arm(root: Path | str, params_path: Path | str | None = None) -> Arm:
    path = Path(params_path) if params_path else Path(root) / "mas" / CONFIG_NAME
    params, text = load_params(path)
    static = {
        "orchestrator_mode": params.orchestrator_mode,
        "params": params.to_dict(),
        "mas_config_sha256": _sha(text),
        "prompt_sha256": {r: _sha(SYSTEM_PROMPTS[r]) for r in ROLES},
    }

    def run(ctx: ArmContext) -> LoopOutcome:
        return MasEngine(ctx, params, static).run()

    return Arm(system="multi_agent", run_tag="mas",
               prompt_text="\n\n".join(SYSTEM_PROMPTS[r] for r in ROLES),
               run=run, summary_fields={"mas": dict(static)}, run_files={"mas_config_used.yaml": text})
