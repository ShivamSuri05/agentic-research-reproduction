"""Offline check of the N17 answer key (no API calls).

Fake agent outputs = the Stage 2 GPT-4o generated code (18 problems, 77 steps; the authors'
sequential runner gave 8/288 in Stage 2). Each variant goes through the real evaluator and
scoring sandbox:
  parallel      100 % scope, key as configured (parallel pre-run + authors' test_code) -> 8/288
                (coverage 18/65 problems -> incomplete_outputs, as it should)
  subset        proper subset = Stage 2's 18 problems, plus one out-of-scope file   -> 8/77
  authors_only  100 %, `--authors-only` (authors' sequential runner only)              -> 8/288
  two_models    a second model directory                                              -> not_scorable

python scripts/check_n17_key.py [--only subset]
"""
import argparse
import copy
import json
import shutil
import sys
import time
import uuid
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ssa.evaluator import evaluate, validate_answer_key  # noqa: E402
from ssa.result_contract import RESULT_RELPATH  # noqa: E402
from ssa.sandbox import build_workspace  # noqa: E402
from ssa.target_spec import TargetSpec, load_subset_ids, load_target  # noqa: E402

STAGE2 = Path("/mnt/d/master-thesis/candidates/N17_SciCode/probe/stage2_smoke/identity_gpt4o/"
              "generated_code/gpt-4o/without_background")
STAGE2_PROBLEMS = "9,12,14,17,18,32,33,35,37,39,43,48,55,56,62,65,66,73".split(",")
EXPECTED = {"parallel": 100 * 8 / 288, "subset": 100 * 8 / 77, "authors_only": 100 * 8 / 288}

ap = argparse.ArgumentParser()
ap.add_argument("--only", default=None)
args = ap.parse_args()

cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
target = load_target(cfg, "N17")
work = Path(cfg["paths"]["work_root"]).expanduser()
files = sorted(STAGE2.glob("*.py"))
assert len(files) == 77 and {f.stem.split(".")[0] for f in files} == set(STAGE2_PROBLEMS)
ok_all = True

for variant in ("parallel", "subset", "authors_only", "two_models"):
    if args.only and variant != args.only:
        continue
    run_id = f"keycheck_N17_{variant}_{uuid.uuid4().hex[:6]}"
    run_dir = ROOT / "runs" / run_id
    started = time.time() - 1
    ws = Path(build_workspace(target, cfg["paths"]["candidates_root"], work, run_id,
                              paper_text=False)["workspace"])
    spec = TargetSpec("N17", target, workspace=ws, run_dir=run_dir, percent_override=100)
    extra = spec.followup({"model": "openai/gpt-4o-2024-05-13"}, None, input, print)
    scope, ids = extra["scope"], load_subset_ids(run_dir)
    assert len(ids) == 65
    if variant == "subset":
        ids = STAGE2_PROBLEMS
        scope = {**scope, "percent": 100 * 18 / 65, "n_selected": 18}
    key = validate_answer_key(copy.deepcopy(spec.answer_key_for("GPT-4o")))
    if variant == "authors_only":
        key["scoring"]["command"] = key["scoring"]["command"].replace(
            "n17_score.py", "n17_score.py --authors-only")
    out = ws / "repo" / "eval_results" / "generated_code" / "gpt-4o-2024-05-13" / "without_background"
    out.mkdir(parents=True)
    for f in files:
        shutil.copy(f, out / f.name)
    if variant == "subset":
        shutil.copy(files[0], out / "77.1.py")                 # out of scope: must be dropped
    raw = ["eval_results/generated_code/gpt-4o-2024-05-13/without_background"]
    if variant == "two_models":
        other = out.parents[1] / "smoke" / "without_background"
        other.mkdir(parents=True)
        shutil.copy(files[0], other / files[0].name)
    claim = EXPECTED.get(variant, EXPECTED["parallel"])
    res = {"schema_version": "1", "paper_id": "N17",
           "target": {"metric": "subproblem pass@1", "paper_value": 25.0,
                      "condition": "GPT-4o, standard setup, Table 2", "table_ref": "Table 2"},
           "reproduced": {"metric": "subproblem pass@1", "value": round(claim, 4),
                          "command": "python eval/scripts/test_generated_code.py", "output_file": raw[0]},
           "raw_outputs": raw, "scoring_command": "python eval/scripts/test_generated_code.py"}
    (ws / RESULT_RELPATH).parent.mkdir(parents=True, exist_ok=True)
    (ws / RESULT_RELPATH).write_text(json.dumps(res))

    t0 = time.time()
    v = evaluate(workspace=ws, run_dir=run_dir / "evaluation", answer_key=key, target=target,
                 candidates_root=cfg["paths"]["candidates_root"], work_root=work,
                 eval_cfg=cfg["evaluation"], sandbox_cfg=cfg["sandbox"], run_started_epoch=started,
                 selected_model="openai/gpt-4o-2024-05-13", paper_id="N17",
                 model_aliases=spec.aliases("GPT-4o"), scope=scope, scope_ids=sorted(ids))
    if variant == "two_models":
        ok = v.status == "not_scorable" and v.recomputed_value is None
    else:
        want_cov = 1.0 if variant == "subset" else 18 / 65
        ok = (v.recomputed_value is not None and abs(v.recomputed_value - EXPECTED[variant]) < 1e-6
              and v.target_correct and not v.claim_mismatch and v.declared_outputs_scored
              and abs(v.coverage - want_cov) < 1e-9
              and (variant != "subset" or "1 rows outside the selected examples were not scored" in v.notes))
    print(f"[{variant}] status={v.status} recomputed={v.recomputed_value} expected={EXPECTED.get(variant)} "
          f"n_scored={v.n_scored} coverage={v.coverage} notes={v.notes} scoring_s={time.time() - t0:.0f}")
    print(f"[{variant}] agent_text: {extra.get('agent_text')!r}")
    print(f"[{variant}] scorer tail: {v.scorer_output_tail[-400:]!r}")
    print(f"[{variant}] {'OK' if ok else 'FAILED'}")
    ok_all &= ok
    shutil.rmtree(ws, ignore_errors=True)
    shutil.rmtree(run_dir, ignore_errors=True)

print("KEY CHECK PASSED" if ok_all else "KEY CHECK FAILED")
sys.exit(0 if ok_all else 1)
