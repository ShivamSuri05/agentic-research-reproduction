"""Evaluate one finished run.

python scripts/evaluate_run.py --target N27 --answer-key answer_keys/N27.yaml \
    --workspace ~/ssa_work/<run_id> --run-dir runs/<run_id>
Verdict is written to runs/<run_id>/evaluation/verdict.json.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ssa.evaluator import evaluate, load_answer_key  # noqa: E402
from ssa.logger import TraceLogger  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--target", required=True)
ap.add_argument("--answer-key", required=True)
ap.add_argument("--workspace", required=True)
ap.add_argument("--run-dir", required=True)
ap.add_argument("--run-started-epoch", type=float, default=None)
args = ap.parse_args()

cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
target = cfg["targets"][args.target]
key = load_answer_key(args.answer_key)
if key["paper_id"] != args.target:
    sys.exit("answer key paper_id does not match --target")

eval_dir = Path(args.run_dir) / "evaluation"
with TraceLogger(eval_dir, f"eval_{args.target}_{int(time.time())}") as lg:
    v = evaluate(
        workspace=Path(os.path.expanduser(args.workspace)),
        run_dir=eval_dir,
        answer_key=key,
        target=target,
        candidates_root=cfg["paths"]["candidates_root"],
        work_root=os.path.expanduser(cfg["paths"]["work_root"]),
        eval_cfg=cfg["evaluation"],
        sandbox_cfg=cfg["sandbox"],
        run_started_epoch=args.run_started_epoch,
        logger=lg,
    )
print(json.dumps(v.to_dict(), indent=2))
