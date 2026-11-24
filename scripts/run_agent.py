"""Run the single-agent baseline once.

python scripts/run_agent.py --target N27 --smoke    # 5 steps, $0.25 cap, excluded from baseline
python scripts/run_agent.py --target N27            # full run with config limits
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
from ssa.orchestrator import run_once  # noqa: E402
from ssa.sandbox import Sandbox  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--target", required=True)
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--pilot", action="store_true")
ap.add_argument("--answer-key", default=None)
args = ap.parse_args()

cfg_text = (ROOT / "config.yaml").read_text(encoding="utf-8")
cfg = yaml.safe_load(cfg_text)
if args.target not in cfg["targets"]:
    sys.exit(f"unknown target {args.target}")
if "TBD" in json.dumps(cfg["targets"][args.target]):
    sys.exit(f"target {args.target} still has TBD fields in config.yaml")

load_dotenv(ROOT / ".env")
akey = os.environ[cfg["agent_llm"]["api_key_env"]]
rkey = os.environ[cfg["reproduced_model"]["api_key_env"]]
base, c, s = cfg["cost"]["openrouter_base_url"], cfg["cost"], cfg["sandbox"]

summary = run_once(
    cfg=cfg, cfg_text=cfg_text, target_id=args.target,
    runs_dir=ROOT / "runs", harness_root=ROOT, secrets=[akey, rkey],
    llm_factory=lambda lg, m: from_config(cfg, akey, lg, m),
    meter_factory=lambda lg: CostMeter(
        KeyUsageClient(akey, base), KeyUsageClient(rkey, base), logger=lg,
        settle_seconds=c["settle_seconds"], settle_polls=c["settle_polls"],
        mismatch_tolerance_usd=c["mismatch_tolerance_usd"]),
    sandbox_factory=lambda ws: Sandbox(ws, rkey, s["timeout_s"], s["mem_mb"],
                                       s["max_output_chars"], s["bwrap_bin"]),
    checkpoints_factory=lambda lg: Checkpoints(lg, mode="interactive"),
    smoke=args.smoke, pilot=args.pilot, answer_key_path=args.answer_key)

loop, cost = summary.get("loop", {}), summary.get("cost", {})
print(f"\nstatus:      {summary['status']}")
if loop:
    print(f"stop_reason: {loop['stop_reason']}  steps={loop['steps']}  tool_calls={loop['tool_calls']}  "
          f"result_written={loop['result_written']}  elapsed={loop['elapsed_s']}s")
    if loop.get("error"):
        print(f"error:       {loop['error']}")
if "agent_usd_final" in cost:
    print(f"cost:        agent ${cost['agent_usd_final']:.6f}  repro ${cost['repro_usd_final']:.6f}  "
          f"late_settled={cost['late_settled']}")
print(f"evaluation:  {summary.get('evaluation', {}).get('status')}  "
      f"{summary.get('evaluation', {}).get('note', '')}")
print(f"summary:     {summary['run_dir']}/run_summary.json")
