"""Run the single-agent baseline once.

python scripts/run_agent.py --target N27 --smoke    # 5 steps, $0.25 cap, excluded from baseline
python scripts/run_agent.py --target N27            # full run with config limits
python scripts/run_agent.py --target N32 --pilot --target-model "GPT-3.5-Turbo (16K)" \
    --target-condition 5 --subset-percent 30        # skips the three selection prompts
"""
import argparse
import json
import os
import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ssa.agent_loop import Checkpoints  # noqa: E402
from ssa.cost_meter import CostMeter, KeyUsageClient  # noqa: E402
from ssa.llm_client import from_config  # noqa: E402
from ssa.openrouter_catalog import AvailabilityChecker  # noqa: E402
from ssa.orchestrator import run_once  # noqa: E402
from ssa.sandbox import Sandbox  # noqa: E402
from ssa.target_spec import TargetSpec, load_target, subset_grading_problems  # noqa: E402


def load_api_keys(cfg: dict, environ=os.environ) -> tuple[str, str]:
    """Return (agent_key, repro_key), each from its own host env var. Never prints a key."""
    agent_env = cfg["agent_llm"]["api_key_env"]
    repro_env = cfg["reproduced_model"]["api_key_env"]
    if agent_env == repro_env:
        sys.exit(f"config error: reproduced_model.api_key_env must differ from "
                 f"agent_llm.api_key_env (both are {agent_env})")
    missing = [name for name in (agent_env, repro_env) if not environ.get(name, "").strip()]
    if missing:
        sys.exit(f"missing API key env var(s): {', '.join(missing)} "
                 f"(set in the environment or {ROOT / '.env'})")
    akey, rkey = environ[agent_env].strip(), environ[repro_env].strip()
    if akey == rkey:
        sys.exit(f"{repro_env} has the same value as {agent_env}; the reproduced model "
                 f"needs its own key so its spend is metered separately")
    return akey, rkey


def main(argv=None, arm=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--answer-key", default=None)
    ap.add_argument("--target-model", default=None,
                    help="select a paper-reported model by name without prompting")
    ap.add_argument("--target-condition", default=None,
                    help="configured result of that model (1-based number or exact label)")
    ap.add_argument("--subset-percent", type=float, default=None,
                    help="percent of examples to run (targets with a subset block); 100 = full")
    args = ap.parse_args(argv)

    cfg_text = (ROOT / "config.yaml").read_text(encoding="utf-8")
    cfg = yaml.safe_load(cfg_text)
    if args.target not in cfg["targets"]:
        sys.exit(f"unknown target {args.target}")
    target = load_target(cfg, args.target)
    if "TBD" in json.dumps(target):
        sys.exit(f"target {args.target} still has TBD fields in config.yaml or its answer-key file")
    problems = subset_grading_problems(target)
    if problems:
        sys.exit("subset offered but not gradable:\n  " + "\n  ".join(problems))

    load_dotenv(ROOT / ".env")
    akey, rkey = load_api_keys(cfg)
    base, c, s = cfg["cost"]["openrouter_base_url"], cfg["cost"], cfg["sandbox"]

    run_kwargs = {"arm": arm} if arm is not None else {}
    summary = run_once(
        cfg=cfg, cfg_text=cfg_text, target_id=args.target,
        runs_dir=ROOT / "runs", harness_root=ROOT, secrets=[akey, rkey],
        llm_factory=lambda lg, m: from_config(cfg, akey, lg, m),
        meter_factory=lambda lg: CostMeter(
            KeyUsageClient(akey, base, logger=lg, retry_cfg=c.get("retry")),
            KeyUsageClient(rkey, base, logger=lg, retry_cfg=c.get("retry")), logger=lg,
            settle_seconds=c["settle_seconds"], settle_polls=c["settle_polls"],
            mismatch_tolerance_usd=c["mismatch_tolerance_usd"]),
        sandbox_factory=lambda ws, repro_key=None: Sandbox(
            ws, repro_key, s["timeout_s"], s["mem_mb"], s["max_output_chars"], s["bwrap_bin"],
            repro_api_key_env=cfg["reproduced_model"]["sandbox_env_name"]),
        checkpoints_factory=lambda lg, timer: Checkpoints(lg, mode="interactive", timer=timer),
        catalog_check_factory=lambda lg, run_dir: AvailabilityChecker(
            base_url=base, routes=TargetSpec(args.target, target).routes(),
            cost_estimate=target.get("cost_estimate"),
            snapshot_path=run_dir / "openrouter_models_snapshot.json", logger=lg),
        repro_api_key=rkey,
        smoke=args.smoke, pilot=args.pilot, answer_key_path=args.answer_key,
        target_model_override=args.target_model,
        target_condition_override=args.target_condition,
        subset_percent_override=args.subset_percent, **run_kwargs)

    loop, cost = summary.get("loop", {}), summary.get("cost", {})
    print(f"\nstatus:      {summary['status']}")
    if loop:
        print(f"stop_reason: {loop['stop_reason']}  steps={loop['steps']}  tool_calls={loop['tool_calls']}  "
              f"result_written={loop['result_written']}  elapsed={loop['elapsed_s']}s")
        if loop.get("error"):
            print(f"error:       {loop['error']}")
    for role, u in ((summary.get("mas") or {}).get("roles") or {}).items():
        print(f"  {role:<12} turns={u['turns']} steps={u['steps']} env_tool_calls={u['env_tool_calls']} "
              f"cost=${u['cost_usd']:.4f} cached={u['cached_tokens']}/{u['prompt_tokens']}")
    if "agent_usd_final" in cost:
        print(f"cost:        agent ${cost['agent_usd_final']:.6f}  repro ${cost['repro_usd_final']:.6f}  "
              f"late_settled={cost['late_settled']}")
    print(f"evaluation:  {summary.get('evaluation', {}).get('status')}  "
          f"{summary.get('evaluation', {}).get('note', '')}")
    verdict = summary.get("evaluation", {}).get("verdict") or {}
    if verdict:
        ci = verdict.get("ci") or {}
        print(f"verdict:     {verdict.get('status')}  recomputed={verdict.get('recomputed_value')}  "
              f"paper={verdict.get('paper_value')}  rel_err={verdict.get('relative_error')}"
              + (f"  CI=[{ci['low']:.2f}, {ci['high']:.2f}] n={ci['n']}" if ci else ""))
    print(f"summary:     {summary['run_dir']}/run_summary.json")
    return summary


if __name__ == "__main__":
    main()
