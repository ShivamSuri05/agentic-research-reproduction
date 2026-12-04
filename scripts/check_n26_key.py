"""Offline check of the N26 answer key: cached paper responses as fake agent outputs -> real
compute_accuracy.py (bwrap) -> verdict. Also checks the copy flag and that tampered gold is ignored.

python scripts/check_n26_key.py                 # 5 % of the pool
python scripts/check_n26_key.py --percent 100
No API calls.
"""
import argparse
import json
import random
import re
import shutil
import sys
import time
import uuid
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ssa.evaluator import _reference_rows, evaluate, validate_answer_key  # noqa: E402
from ssa.result_contract import RESULT_RELPATH  # noqa: E402
from ssa.sandbox import build_workspace  # noqa: E402
from ssa.target_spec import TargetSpec, load_subset_ids, load_target  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--percent", type=float, default=5.0)
args = ap.parse_args()

cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
target = load_target(cfg, "N26")
work = Path(cfg["paths"]["work_root"]).expanduser()
ok_all = True

for variant in ("copied", "edited"):
    run_id = f"keycheck_N26_{variant}_{uuid.uuid4().hex[:6]}"
    run_dir = ROOT / "runs" / run_id
    started = time.time() - 1
    ws = Path(build_workspace(target, cfg["paths"]["candidates_root"], work, run_id,
                              paper_text=False)["workspace"])
    spec = TargetSpec("N26", target, workspace=ws, run_dir=run_dir,
                      condition_override="1", percent_override=args.percent)
    extra = spec.followup({"model": "openai/gpt-4o-2024-05-13"}, None, input, print)
    cond = extra["condition"]["label"]
    key = validate_answer_key(spec.answer_key_for("GPT-4o", cond))
    ids = set(load_subset_ids(run_dir))
    ref = _reference_rows(target, cfg["paths"]["candidates_root"], key["predictions"]["reference"])
    in_scope = [r for r in ref if r["question_id"] in ids]

    # expected: compute_accuracy Level 1 in reference order, one random.seed(12345)
    random.seed(12345)
    hits = 0
    for r in in_scope:
        m = re.search(r"answer is \(?([A-J])\)?", r["response"])
        pred = m.group(1) if m else random.choice(["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"])
        hits += pred == r["answer"]
    expected = 100 * hits / len(in_scope)

    by_subject = defaultdict(list)          # HEAD writes <subject>_result.json arrays
    for r in in_scope:
        out = {k: r[k] for k in ("question_id", "question", "options", "category", "src")}
        out["answer"] = "A"                # tampered gold: must be ignored
        out["model_outputs"] = r["response"] if variant == "copied" else r["response"] + " "
        by_subject[r["category"]].append(out)
    for subject, rows in by_subject.items():
        p = ws / "repo" / "eval_results" / f"{subject}_result.json"
        p.write_text(json.dumps(rows), encoding="utf-8")
    raw = sorted(f"eval_results/{s}_result.json" for s in by_subject)

    res = {"schema_version": "1", "paper_id": "N26",
           "target": {"metric": "accuracy", "paper_value": 72.6, "condition": "GPT-4o, CoT 5-shot, overall",
                      "table_ref": "Table 2"},
           "reproduced": {"metric": "accuracy", "value": round(expected / 100, 4),
                          "command": "python compute_accuracy.py eval_results", "output_file": raw[0]},
           "raw_outputs": raw, "scoring_command": "python compute_accuracy.py eval_results"}
    (ws / RESULT_RELPATH).parent.mkdir(parents=True, exist_ok=True)
    (ws / RESULT_RELPATH).write_text(json.dumps(res))

    v = evaluate(workspace=ws, run_dir=run_dir / "evaluation", answer_key=key, target=target,
                 candidates_root=cfg["paths"]["candidates_root"], work_root=work,
                 eval_cfg=cfg["evaluation"], sandbox_cfg=cfg["sandbox"], run_started_epoch=started,
                 selected_model="openai/gpt-4o-2024-05-13", paper_id="N26",
                 model_aliases=spec.aliases("GPT-4o"), condition=cond, scope=extra.get("scope"),
                 scope_ids=sorted(ids))
    want_copy = len(in_scope) if variant == "copied" else 0
    pr = v.paired_reference or {}
    ok = (v.recomputed_value is not None and abs(v.recomputed_value - expected) < 1e-9
          and v.coverage == 1.0 and v.target_correct and not v.claim_mismatch
          and v.copy_check["identical"] == want_copy
          and abs(pr.get("value", -1) - expected) < 1e-9 and pr.get("n") == len(in_scope)
          and v.condition_check["rows_other_condition"] == 0 and v.condition_check["rows_unverified"] == 0)
    print(f"[{variant}] n={v.n_scored} status={v.status} recomputed={v.recomputed_value:.4f} "
          f"expected={expected:.4f} ci={v.ci and [round(v.ci['low'], 2), round(v.ci['high'], 2)]} "
          f"paired={pr} copy={v.copy_check} notes={v.notes}")
    print(f"[{variant}] scorer tail: {v.scorer_output_tail[-300:]!r}")
    print(f"[{variant}] {'OK' if ok else 'FAILED'}")
    ok_all &= ok
    shutil.rmtree(ws, ignore_errors=True)
    shutil.rmtree(run_dir, ignore_errors=True)

print("KEY CHECK PASSED" if ok_all else "KEY CHECK FAILED")
sys.exit(0 if ok_all else 1)
