"""Re-evaluate one finished run offline.

python scripts/evaluate_run.py --run-dir runs/<run_id>
python scripts/evaluate_run.py --run-dir runs/<run_id> --answer-key /path/to/one_key.yaml  # ad-hoc single key

Target, selected model, condition, scope (runs/<run_id>/subset.json), workspace and
run start are read from runs/<run_id>/run_summary.json; the answer key comes from
answer_keys/<paper_id>.yaml. Flags override them.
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
from ssa.evaluator import evaluate, load_answer_key, validate_answer_key  # noqa: E402
from ssa.logger import TraceLogger  # noqa: E402
from ssa.target_spec import TargetSpec, load_subset_ids, load_subset_indices, load_target  # noqa: E402


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--target", default=None, help="default: paper_id from run_summary.json")
    ap.add_argument("--answer-key", default=None, help="default: config key for the selected model/result")
    ap.add_argument("--workspace", default=None, help="default: workspace from run_summary.json")
    ap.add_argument("--target-model", default=None, help="default: selected model from run_summary.json")
    ap.add_argument("--target-condition", default=None,
                    help="configured result label (default: the one chosen at the checkpoint)")
    ap.add_argument("--eval-dir", default=None, help="default: <run-dir>/evaluation")
    ap.add_argument("--run-started-epoch", type=float, default=None)
    args = ap.parse_args(argv)

    run_dir = Path(args.run_dir)
    sp = run_dir / "run_summary.json"
    summary = json.loads(sp.read_text(encoding="utf-8")) if sp.is_file() else {}
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    target_id = args.target or summary.get("paper_id")
    if target_id not in cfg["targets"]:
        sys.exit(f"unknown target {target_id!r} (pass --target)")
    target = load_target(cfg, target_id)
    spec = TargetSpec(target_id, target)

    selected = summary.get("target_model") or {}
    model = args.target_model or selected.get("model")
    canon = (spec.canonical(args.target_model) if args.target_model
             else selected.get("canonical_model") or (spec.canonical(model) if model else None))
    condition = args.target_condition or (selected.get("condition") or {}).get("label")
    if args.answer_key:
        key = load_answer_key(args.answer_key)
    else:
        raw = spec.answer_key_for(canon, condition)
        key = validate_answer_key(raw) if raw is not None else None
    if key is not None and key["paper_id"] != target_id:
        sys.exit("answer key paper_id does not match the target")
    workspace = args.workspace or summary.get("workspace")
    if not workspace:
        sys.exit("no workspace in run_summary.json (pass --workspace)")
    started = (args.run_started_epoch if args.run_started_epoch is not None
               else summary.get("run_started_epoch"))

    eval_dir = Path(args.eval_dir) if args.eval_dir else run_dir / "evaluation"
    with TraceLogger(eval_dir, f"eval_{target_id}_{int(time.time())}") as lg:
        v = evaluate(
            workspace=Path(os.path.expanduser(workspace)),
            run_dir=eval_dir,
            answer_key=key,
            target=target,
            candidates_root=cfg["paths"]["candidates_root"],
            work_root=os.path.expanduser(cfg["paths"]["work_root"]),
            eval_cfg=cfg["evaluation"],
            sandbox_cfg=cfg["sandbox"],
            selected_model=model,
            paper_id=target_id,
            model_aliases=spec.aliases(canon) if canon else None,
            condition=condition,
            scope=summary.get("scope") or selected.get("scope"),
            scope_indices=load_subset_indices(run_dir),
            scope_ids=load_subset_ids(run_dir),
            run_started_epoch=started,
            logger=lg,
        )
    print(json.dumps(v.to_dict(), indent=2))
    return v.to_dict()


if __name__ == "__main__":
    main()
