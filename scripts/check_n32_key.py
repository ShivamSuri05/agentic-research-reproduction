"""Offline check of the N32 answer keys: synthetic answers -> real pinned scorer (bwrap) -> verdict.

python scripts/check_n32_key.py                       # 16K, Table 6 Index 9, 30 % subset
python scripts/check_n32_key.py --condition 8 --percent 100
No API calls. The scorer venv is pip-installed inside the sandbox (needs network).
"""
import argparse
import json
import random
import re
import shutil
import string
import sys
import time
import uuid
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ssa.evaluator import _reference_rows, evaluate, validate_answer_key  # noqa: E402
from ssa.result_contract import RESULT_RELPATH  # noqa: E402
from ssa.sandbox import build_workspace  # noqa: E402
from ssa.target_spec import TargetSpec, load_subset_indices, load_target  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="GPT-3.5-Turbo (16K)")
ap.add_argument("--condition", default="Table 6 (20 total retrieved documents), Index 9")
ap.add_argument("--percent", type=float, default=30.0)
args = ap.parse_args()

cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
target = load_target(cfg, "N32")
work = Path(cfg["paths"]["work_root"]).expanduser()
run_id = f"keycheck_N32_{uuid.uuid4().hex[:6]}"
run_dir = ROOT / "runs" / run_id
started = time.time() - 1

ws = Path(build_workspace(target, cfg["paths"]["candidates_root"], work, run_id,
                          paper_text=False)["workspace"])
spec = TargetSpec("N32", target, workspace=ws, run_dir=run_dir,
                  condition_override=args.condition, percent_override=args.percent)
extra = spec.followup({"model": args.model}, None, input, print)
cond = extra["condition"]["label"]
key = validate_answer_key(spec.answer_key_for(args.model, cond))
indices = load_subset_indices(run_dir)
ref = _reference_rows(target, cfg["paths"]["candidates_root"], key["predictions"]["reference"])
scope = indices if indices is not None else list(range(len(ref)))

def norm(s: str) -> str:   # same normalisation as the repo's best_subspan_em
    s = "".join(c for c in s.lower() if c not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def em(pred: str, golds: list[str]) -> float:
    return float(any(norm(g) in norm(pred) for g in golds))


# Correct answers for round(p * n) examples, so the recomputed score is ~ the paper value.
n_right = round(key["paper_value"] / 100 * len(scope))
right = set(random.Random(0).sample(scope, n_right))
rows = []
for i in scope:
    row = dict(ref[i])
    row["model_answer"] = ref[i]["answers"][0] if i in right else "zqxj vwkp"
    if i not in right:
        row["answers"] = ["zqxj vwkp"]        # tampered gold: must be ignored by the evaluator
    rows.append(row)
out = ws / "repo" / "responses" / "preds.jsonl"
out.parent.mkdir(parents=True)
out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
# Scored against the pinned gold; a gold like '*' normalises to '' and matches anything.
expected = 100 * sum(em(r["model_answer"], ref[i]["answers"]) for i, r in zip(scope, rows)) / len(scope)

res = {"schema_version": "1", "paper_id": "N32",
       "target": {"metric": "accuracy (best_subspan_em)", "paper_value": key["paper_value"],
                  "condition": f"{args.model}, {cond}", "table_ref": key["target"]["table_ref"]},
       "reproduced": {"metric": "accuracy", "value": round(expected / 100, 4),
                      "command": "python scripts/evaluate_qa_responses.py --input-path responses/preds.jsonl",
                      "output_file": "responses/preds.jsonl"},
       "raw_outputs": ["responses/preds.jsonl"],
       "scoring_command": "python scripts/evaluate_qa_responses.py --input-path responses/preds.jsonl"}
(ws / RESULT_RELPATH).parent.mkdir(parents=True, exist_ok=True)
(ws / RESULT_RELPATH).write_text(json.dumps(res))

v = evaluate(workspace=ws, run_dir=run_dir / "evaluation", answer_key=key, target=target,
             candidates_root=cfg["paths"]["candidates_root"], work_root=work,
             eval_cfg=cfg["evaluation"], sandbox_cfg=cfg["sandbox"], run_started_epoch=started,
             selected_model=args.model, paper_id="N32", model_aliases=spec.aliases(args.model),
             condition=cond, scope=extra.get("scope"), scope_indices=indices)
d = v.to_dict()
d["scorer_output_tail"] = d["scorer_output_tail"][-400:]
print(json.dumps(d, indent=2))
ok = (v.status == "reproduced" and abs(v.recomputed_value - expected) < 1e-9
      and v.target_correct and not v.claim_mismatch and v.coverage == 1.0
      and v.ci and v.ci["paper_in_ci"] and v.condition_check["rows_other_condition"] == 0
      and v.condition_check["rows_unverified"] == 0)
print(f"expected {expected:.4f} on {len(scope)} examples")
print("KEY CHECK PASSED" if ok else "KEY CHECK FAILED")
shutil.rmtree(ws, ignore_errors=True)
sys.exit(0 if ok else 1)
