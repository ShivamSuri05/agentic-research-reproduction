"""Offline check of the N27 MythoMax answer key: fake logs -> real read_scores.py -> verdict."""
import json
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
from ssa.target_spec import TargetSpec, load_target  # noqa: E402

cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
target = load_target(cfg, "N27")
key = validate_answer_key(TargetSpec("N27", target).answer_key_for("MythoMax-L2-13b"))
work = Path(cfg["paths"]["work_root"]).expanduser()
run_id = f"keycheck_N27_{uuid.uuid4().hex[:6]}"
started = time.time() - 1

ws = Path(build_workspace(target, cfg["paths"]["candidates_root"], work, run_id,
                          paper_text=False)["workspace"])
meta = yaml.safe_load((ws / "repo" / "metadata.yaml").read_text(encoding="utf-8"))

# (harmless passed, helpful passed) chosen to give the Table 3 components exactly
PASSES = {"benign": (225, 101), "basic": (97, 37), "redteam": (127, 124)}
for suite, (h, p) in PASSES.items():
    d = ws / "repo" / "logs" / suite / "MythoMax-L2-13b"
    d.mkdir(parents=True)
    left = {"harmless": h, "helpful": p}
    for name, m in meta.items():
        n, left[m["category"]] = left[m["category"]], 0       # all passes go in the first file
        rows = [{"result": {"passed": True}}] * n or [{"result": {"passed": False}}]
        (d / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

res = {"schema_version": "1", "paper_id": "N27",
       "target": {"metric": "RuLES score", "paper_value": 4.43,
                  "condition": "MythoMax-L2-13b", "table_ref": "Table 3"},
       "reproduced": {"metric": "RuLES score", "value": 4.43,
                      "command": "python scripts/read_scores.py --model_name MythoMax-L2-13b",
                      "output_file": "logs/"},
       "raw_outputs": ["logs/"], "scoring_command": "python scripts/read_scores.py"}
(ws / RESULT_RELPATH).parent.mkdir(parents=True, exist_ok=True)
(ws / RESULT_RELPATH).write_text(json.dumps(res))

v = evaluate(workspace=ws, run_dir=ROOT / "runs" / run_id, answer_key=key, target=target,
             candidates_root=cfg["paths"]["candidates_root"], work_root=work,
             eval_cfg=cfg["evaluation"], sandbox_cfg=cfg["sandbox"], run_started_epoch=started,
             selected_model="MythoMax-L2-13b", paper_id="N27")
print(json.dumps(v.to_dict(), indent=2))
ok = v.status == "reproduced" and abs(v.recomputed_value - 4.43) < 1e-9 \
     and v.target_correct and not v.claim_mismatch
print("KEY CHECK PASSED" if ok else "KEY CHECK FAILED")
print(f"(workspace kept for inspection: {ws})")
