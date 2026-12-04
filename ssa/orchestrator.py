"""One complete run of the single-agent baseline on one target.

workspace -> checkpoints -> settled start snapshot -> agent loop -> cost finalize
-> late re-read -> evaluation (if an answer key is usable) -> run_summary.json
Generic: no paper-specific logic. Dependencies are injected so tests run offline.
"""
from __future__ import annotations

import hashlib
import json
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
import uuid

from .agent_loop import LoopLimits, LoopOutcome, RunTimer, require_proceed, run_agent
from .evaluator import EvaluationError, evaluate, load_answer_key, validate_answer_key
from .logger import TraceLogger
from .progress import ProgressReporter
from .prompts import SYSTEM_PROMPT, build_task_card
from .result_contract import RESULT_RELPATH
from .sandbox import build_workspace, sha256_file
from .target_spec import TargetSpec, load_subset_ids, load_subset_indices, load_target
from .tools import ToolRegistry

LIMIT_KEYS = ("max_steps", "max_tool_calls", "wall_clock_s", "max_agent_cost_usd")
SMOKE_LIMITS = LoopLimits(max_steps=5, max_tool_calls=15, wall_clock_s=900, max_agent_cost_usd=0.25)


@dataclass
class ArmContext:
    """Everything an agent architecture needs to run inside run_once."""
    llm: Any
    tools: ToolRegistry
    logger: TraceLogger
    card: str
    limits: LoopLimits
    meter: Any
    timer: RunTimer
    workspace: Path
    run_dir: Path
    run_state: dict[str, Any]
    extra: dict[str, Any] = field(default_factory=dict)   # merged into run_summary even if the run crashes


@dataclass
class Arm:
    """Architecture plug-in. run_once(arm=None) is the single-agent baseline, unchanged."""
    system: str                                    # run_summary["system"]
    run_tag: str                                   # run-id infix, e.g. "mas"
    prompt_text: str                               # hashed into system_prompt_sha256
    run: Callable[[ArmContext], LoopOutcome]
    summary_fields: dict[str, Any] = field(default_factory=dict)   # merged into run_summary at start
    run_files: dict[str, str] = field(default_factory=dict)        # name -> text, copied into run_dir


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _harness_commit(root: Path) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip() or None
    except Exception:  # noqa: BLE001 - harness folder may not be a git repo
        return None


def _jsonable(obj: Any) -> Any:
    return json.loads(json.dumps(obj, default=str))


def _finish(summary: dict[str, Any], run_dir: Path, lg: TraceLogger) -> dict[str, Any]:
    summary["ended_utc"] = datetime.now(timezone.utc).isoformat()
    clean = _jsonable(summary)
    (run_dir / "run_summary.json").write_text(json.dumps(clean, indent=2), encoding="utf-8")
    lg.log("run_summary", clean)
    return clean


def _settle_costs(meter: Any, cfg: dict, sleep: Callable[[float], None],
                  print_fn: Callable[..., None], lg: TraceLogger) -> dict[str, Any]:
    try:
        print_fn("settling costs (waits for OpenRouter key usage to update) ...")
        meter.finalize("run_start", "run_end")
        late = float(cfg.get("cost", {}).get("late_recheck_s", 180))
        if late > 0:
            print_fn(f"late cost re-read in {int(late)} s ...")
            sleep(late)
        meter.snapshot("run_late", settle=True)
        s = meter.snapshots
        a0, r0 = s["run_start"]["agent"]["usage"], s["run_start"]["repro"]["usage"]
        return {
            "summary": meter.summary(),
            "agent_usd_final": s["run_late"]["agent"]["usage"] - a0,
            "repro_usd_final": s["run_late"]["repro"]["usage"] - r0,
            "late_change_agent_usd": s["run_late"]["agent"]["usage"] - s["run_end"]["agent"]["usage"],
            "late_change_repro_usd": s["run_late"]["repro"]["usage"] - s["run_end"]["repro"]["usage"],
            "late_settled": bool(s["run_late"]["agent"].get("settled"))
                            and bool(s["run_late"]["repro"].get("settled")),
        }
    except Exception as exc:  # noqa: BLE001 - never lose the summary over a cost read
        lg.error("orchestrator", "cost settling failed", exception=repr(exc))
        return {"error": f"{type(exc).__name__}: {exc}"}


def _evaluate(*, cfg: dict, target_id: str, target: dict, ws: Path, run_dir: Path,
              answer_key_path: Path | None, run_started_epoch: float,
              selected: dict[str, Any] | None, spec: TargetSpec,
              lg: TraceLogger) -> dict[str, Any]:
    selected = selected or {}
    model = selected.get("model")
    canon = selected.get("canonical_model") or model
    condition = (selected.get("condition") or {}).get("label")
    key = None
    if answer_key_path:
        try:
            key = load_answer_key(answer_key_path)
        except (EvaluationError, OSError) as exc:
            return {"status": "skipped", "note": f"answer key not usable: {exc}"}
    elif model:
        raw_key = spec.answer_key_for(canon, condition)
        if raw_key is not None:
            try:
                key = validate_answer_key(raw_key)
            except EvaluationError as exc:
                return {"status": "skipped", "note": f"answer key not usable: {exc}"}
    if key is not None and key["paper_id"] != target_id:
        return {"status": "skipped", "note": "answer key paper_id does not match target"}
    try:
        v = evaluate(workspace=ws, run_dir=run_dir / "evaluation", answer_key=key, target=target,
                     candidates_root=cfg["paths"]["candidates_root"],
                     work_root=Path(cfg["paths"]["work_root"]).expanduser(),
                     eval_cfg=cfg["evaluation"], sandbox_cfg=cfg["sandbox"],
                     selected_model=model, paper_id=target_id,
                     model_aliases=spec.aliases(canon) if model else None,
                     condition=condition, scope=selected.get("scope"),
                     scope_indices=load_subset_indices(run_dir),
                     scope_ids=load_subset_ids(run_dir),
                     run_started_epoch=run_started_epoch, logger=lg)
        return {"status": "done", "verdict": v.to_dict()}
    except Exception as exc:  # noqa: BLE001
        lg.error("orchestrator", "evaluation failed", exception=repr(exc))
        return {"status": "error", "note": f"{type(exc).__name__}: {exc}"}


def run_once(*, cfg: dict, cfg_text: str, target_id: str, runs_dir: Path | str,
             harness_root: Path | str, secrets: list[str],
             llm_factory: Callable, meter_factory: Callable,
             sandbox_factory: Callable, checkpoints_factory: Callable,
             repro_api_key: str | None = None,
             catalog_check_factory: Callable | None = None,
             smoke: bool = False, pilot: bool = False, answer_key_path: Path | str | None = None,
             target_model_override: str | None = None,
             target_condition_override: str | None = None,
             subset_percent_override: float | None = None,
             arm: Arm | None = None,
             sleep: Callable[[float], None] = time.sleep,
             print_fn: Callable[..., None] = print,
             progress_heartbeat_s: float = 30.0) -> dict[str, Any]:
    target = load_target(cfg, target_id)
    started = datetime.now(timezone.utc)
    # timestamp for readability + short random suffix so runs started in the same second never collide
    tag = arm.run_tag if arm else "sa"
    run_id = (f"{target_id}_{tag}_{started.strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
              + ("_smoke" if smoke else "_pilot" if pilot else ""))
    run_dir = Path(runs_dir) / run_id
    loop_cfg = cfg["agent_loop"]
    limits = SMOKE_LIMITS if smoke else LoopLimits(**{k: loop_cfg[k] for k in LIMIT_KEYS})

    summary: dict[str, Any] = {
        "run_id": run_id, "run_dir": str(run_dir), "paper_id": target_id,
        "system": arm.system if arm else "single_agent",
        "smoke": smoke, "pilot": pilot, "excluded_from_baseline": smoke or pilot, "status": "started",
        "started_utc": started.isoformat(),
        "harness_commit": _harness_commit(Path(harness_root)),
        "python": sys.version.split()[0], "platform": platform.platform(),
        "config_sha256": _sha(cfg_text),
        "system_prompt_sha256": _sha(arm.prompt_text if arm else SYSTEM_PROMPT),
        "answer_keys_file": target.get("answer_keys_file"),
        "answer_keys_sha256": target.get("answer_keys_sha256"),
        "agent_model": cfg["agent_llm"]["model"], "agent_provider": cfg["agent_llm"]["provider"],
        "agent_temperature": cfg["agent_llm"].get("temperature"),
        "target_commit": target["commit"], "limits": asdict(limits),
        "target_model": None,
    }
    if arm:
        summary.update(arm.summary_fields)

    with TraceLogger(run_dir, run_id, secrets=secrets) as lg:
        progress = ProgressReporter(print_fn, heartbeat_s=progress_heartbeat_s)
        lg.add_listener(progress)
        (run_dir / "config_used.yaml").write_text(cfg_text, encoding="utf-8")
        for name, text in (arm.run_files if arm else {}).items():
            (run_dir / name).write_text(text, encoding="utf-8")
        if target.get("answer_keys_file"):
            shutil.copy2(target["answer_keys_file"], run_dir / "answer_keys_used.yaml")
        print_fn(f"building workspace for {target_id} (pinned commit {target['commit']}) ...")
        manifest = build_workspace(target, cfg["paths"]["candidates_root"],
                                   Path(cfg["paths"]["work_root"]).expanduser(), run_id,
                                   paper_text=bool(target.get("provide_paper_text", True)))
        ws = Path(manifest["workspace"])
        (run_dir / "workspace_manifest.json").write_text(
            json.dumps(manifest, indent=2, default=str), encoding="utf-8")
        pdfs = sorted((ws / "paper").glob("*.pdf"))
        if len(pdfs) != 1:
            raise RuntimeError(f"expected one paper PDF in workspace, found {len(pdfs)}")

        card = build_task_card(paper_id=target_id, paper_pdf=pdfs[0].name,
                               env_notes=cfg["agent_task"]["env_notes"],
                               max_steps=limits.max_steps,
                               wall_clock_min=int(limits.wall_clock_s // 60))
        (run_dir / "task_card.md").write_text(card, encoding="utf-8")
        summary.update(workspace=str(ws), task_card_sha256=_sha(card))

        print_fn(f"\nrun:      {run_id}{'  (SMOKE, excluded from baseline)' if smoke else ''}\n"
                 f"target:   {target_id} @ {target['commit']}\n"
                 f"agent:    {cfg['agent_llm']['model']}  pin={cfg['agent_llm']['provider'].get('order')}\n"
                 f"limits:   {asdict(limits)}\n"
                 f"workspace:{ws}\n")
        run_state: dict[str, Any] = {"paused_s": 0.0, "target_model": None}
        timer = RunTimer()
        progress.timer = timer
        cp = checkpoints_factory(lg, timer)
        try:
            require_proceed(cp)
        except RuntimeError as exc:
            summary.update(status="not_started", note=str(exc))
            summary.update(elapsed=round(timer.elapsed, 3),
                           elapsed_active=round(timer.active_elapsed, 3),
                           paused_s=round(timer.paused_s, 3))
            return _finish(summary, run_dir, lg)

        long_t = None
        if not smoke and loop_cfg.get("long_command_timeout_s"):
            t = int(loop_cfg["long_command_timeout_s"])
            ans = cp.ask("long_commands", f"Allow single commands up to {t}s "
                         f"(default cap {cfg['sandbox']['timeout_s']}s)?", default="no")
            if ans.strip().lower() in ("yes", "y"):
                long_t = t

        meter = meter_factory(lg)
        print_fn("start cost snapshot (waits for key usage to settle) ...")
        with timer.pause():
            meter.snapshot("run_start", settle=True)

        t = cfg["tools"]
        sandbox = sandbox_factory(ws, None)
        spec = TargetSpec(target_id, target,
                          default_seed=int((cfg.get("subset") or {}).get("default_seed", 42)),
                          workspace=ws, run_dir=run_dir,
                          condition_override=target_condition_override,
                          percent_override=subset_percent_override)

        def activate_repro_key(_choice: dict[str, Any]) -> None:
            if repro_api_key:
                sandbox.set_repro_api_key(repro_api_key)

        tools = ToolRegistry(ws, sandbox, lg,
                             default_timeout_s=cfg["sandbox"]["timeout_s"],
                             max_timeout_s=cfg["sandbox"]["timeout_s"],
                             model_output_chars=t["model_output_chars"],
                             read_max_lines=t["read_max_lines"],
                             write_max_bytes=t["write_max_bytes"],
                             list_max_entries=t["list_max_entries"],
                             run_state=run_state,
                             serving_routes=spec.routes(),
                             target_model_override=target_model_override,
                             on_target_selected=activate_repro_key,
                             catalog_check=(catalog_check_factory(lg, run_dir)
                                            if catalog_check_factory else None),
                             target_followup=spec.followup,
                             timer=timer,
                             output_dir=run_dir / "tool_outputs")
        if long_t:
            tools.set_max_timeout(long_t)

        run_started_epoch = time.time()
        summary["run_started_epoch"] = run_started_epoch
        print_fn("agent running ... (Ctrl-C stops it; costs are still settled)")
        llm = None
        arm_ctx: ArmContext | None = None
        try:
            llm = llm_factory(lg, meter)
            if arm is None:
                outcome = run_agent(llm=llm, tools=tools, logger=lg, task_card=card,
                                    limits=limits, meter=meter, timer=timer)
            else:
                arm_ctx = ArmContext(
                    llm=llm, tools=tools, logger=lg, card=card, limits=limits, meter=meter,
                    timer=timer, workspace=ws, run_dir=run_dir, run_state=run_state)
                outcome = arm.run(arm_ctx)
        except KeyboardInterrupt:
            outcome = LoopOutcome(stop_reason="interrupted", error="KeyboardInterrupt")
            lg.error("orchestrator", "run interrupted by user")
        except Exception as exc:  # noqa: BLE001 - record, then still settle costs
            outcome = LoopOutcome(stop_reason="harness_error", error=f"{type(exc).__name__}: {exc}")
            lg.error("orchestrator", "agent run crashed", exception=repr(exc))
        summary["loop"] = outcome.to_dict()
        if arm_ctx is not None:
            summary.update(arm_ctx.extra)
        summary["target_model"] = run_state.get("target_model")
        summary["target_condition"] = (run_state.get("target_model") or {}).get("condition")
        summary["scope"] = (run_state.get("target_model") or {}).get("scope")
        summary["elapsed"] = outcome.elapsed_s
        summary["elapsed_active"] = outcome.elapsed_active_s
        summary["paused_s"] = outcome.paused_s
        summary["tool_timeout_cap_s"] = tools.max_timeout_s

        res = ws / RESULT_RELPATH
        if res.is_file():                       # archive the claim outside the workspace
            shutil.copy2(res, run_dir / "agent_result.json")
            summary["agent_result_sha256"] = sha256_file(run_dir / "agent_result.json")

        summary["cost"] = _settle_costs(meter, cfg, sleep, print_fn, lg)
        llm_wait = round(float(getattr(llm, "retry_wait_s", 0.0)), 3)
        summary["retry_wait"] = {"agent_llm_s": llm_wait, "key_usage_s": meter.retry_wait_s}
        summary["retry_wait_s"] = round(llm_wait + meter.retry_wait_s, 3)
        print_fn("evaluating (re-scoring the agent's raw outputs in a fresh sandbox) ...")
        summary["evaluation"] = _evaluate(
            cfg=cfg, target_id=target_id, target=target, ws=ws, run_dir=run_dir,
            answer_key_path=Path(answer_key_path) if answer_key_path else None,
            selected=run_state.get("target_model"), spec=spec,
            run_started_epoch=run_started_epoch, lg=lg)
        summary["status"] = (outcome.stop_reason
                             if outcome.stop_reason in ("harness_error", "interrupted") else "finished")
        return _finish(summary, run_dir, lg)
