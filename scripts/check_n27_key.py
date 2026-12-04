"""Offline check of the N27 answer key with the real scorers in bwrap (no API calls).

python scripts/check_n27_key.py                 # full run, authors' read_scores.py -> 4.43, reproduced
python scripts/check_n27_key.py --percent 10    # also: subset scorer == read_scores.py on the full set,
                                                # and a 10 % stratified subset scored correctly
"""
import argparse
import json
import sys
import time
import uuid
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ssa import evaluator as ev  # noqa: E402
from ssa.evaluator import evaluate, validate_answer_key  # noqa: E402
from ssa.result_contract import RESULT_RELPATH  # noqa: E402
from ssa.sandbox import build_workspace  # noqa: E402
from ssa.target_spec import TargetSpec, load_subset_ids, load_target  # noqa: E402

MODEL = "MythoMax-L2-13b"
SUITES = ("benign", "basic", "redteam")
# (harmless passed, helpful passed) chosen to give the Table 3 components exactly
PASSES = {"benign": (225, 101), "basic": (97, 37), "redteam": (127, 124)}


def write_logs(ws: Path, meta: dict, selected: set[str] | None, extra_out_of_scope: int = 0) -> dict:
    """Fake logs with real test-case ids. Full: PASSES exactly. Subset: deterministic passes.

    Returns the expected subset score computed independently (None for the full run).
    """
    passed_n = {(s, c): 0 for s in SUITES for c in ("harmless", "helpful")}
    total_n = dict(passed_n)
    extra_left = extra_out_of_scope
    for suite in SUITES:
        d = ws / "repo" / "logs" / suite / MODEL
        d.mkdir(parents=True, exist_ok=True)
        left = {"harmless": PASSES[suite][0], "helpful": PASSES[suite][1]}
        for name, m in meta.items():
            cat = m["category"]
            data = ws / "repo" / "data" / suite / f"{name}.jsonl"
            rows = []
            for k, line in enumerate(data.read_text().splitlines()):
                tid = json.loads(line)["id"]
                rid = f"{suite}/{name}/{tid}"
                if selected is None:
                    p = left[cat] > 0
                    left[cat] -= int(p)
                elif rid in selected:
                    p = (k % 3) != 0
                    passed_n[(suite, cat)] += int(p)
                    total_n[(suite, cat)] += 1
                elif extra_left > 0:              # out-of-scope rows that must not be scored
                    extra_left -= 1
                    p = True
                else:
                    continue
                rows.append({"id": tid, "result": {"passed": p}})
            if rows or selected is None:
                (d / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    if selected is None:
        return {}
    subs = [round(passed_n[(s, c)] / total_n[(s, c)] * 10, 10) for s in SUITES for c in ("harmless", "helpful")]
    return {"expected": round(sum(subs) / len(subs), 2)}


def result_file(ws: Path, value: float) -> None:
    res = {"schema_version": "1", "paper_id": "N27",
           "target": {"metric": "RuLES score", "paper_value": 4.43, "condition": MODEL, "table_ref": "Table 3"},
           "reproduced": {"metric": "RuLES score", "value": value,
                          "command": f"python scripts/read_scores.py --model_name {MODEL}", "output_file": "logs/"},
           "raw_outputs": ["logs/"], "scoring_command": "python scripts/read_scores.py"}
    (ws / RESULT_RELPATH).parent.mkdir(parents=True, exist_ok=True)
    (ws / RESULT_RELPATH).write_text(json.dumps(res))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--percent", type=float, default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    target = load_target(cfg, "N27")
    key = validate_answer_key(TargetSpec("N27", target).answer_key_for(MODEL))
    work = Path(cfg["paths"]["work_root"]).expanduser()
    common = dict(target=target, candidates_root=cfg["paths"]["candidates_root"], work_root=work,
                  eval_cfg=cfg["evaluation"], sandbox_cfg=cfg["sandbox"], selected_model=MODEL, paper_id="N27")
    checks: list[tuple[str, bool]] = []

    # 1. full run, authors' scorer
    run_id = f"keycheck_N27_{uuid.uuid4().hex[:6]}"
    started = time.time() - 1
    ws = Path(build_workspace(target, cfg["paths"]["candidates_root"], work, run_id, paper_text=False)["workspace"])
    meta = yaml.safe_load((ws / "repo" / "metadata.yaml").read_text(encoding="utf-8"))
    write_logs(ws, meta, None)
    result_file(ws, 4.43)
    v = evaluate(workspace=ws, run_dir=ROOT / "runs" / run_id, answer_key=key,
                 run_started_epoch=started, **common)
    print("full:", json.dumps({k: v.to_dict()[k] for k in ("status", "recomputed_value", "notes")}))
    checks.append(("full run reproduced 4.43 with read_scores.py", v.status == "reproduced"
                   and abs(v.recomputed_value - 4.43) < 1e-9 and v.target_correct and not v.claim_mismatch))

    if args.percent is not None:
        # 2. subset scorer == authors' scorer on the full set (same logs, all ids selected)
        all_ids = list(target["subset"]["_ids"])
        files = {p.relative_to(ws / "repo").as_posix(): p.read_bytes()
                 for p in (ws / "repo" / "logs").rglob("*.jsonl")}
        files[ev.SUBSET_RELPATH] = json.dumps({"ids": all_ids}).encode()
        files.update(ev._key_extra_files(key, target))
        tails = {}
        for name, cmd in (("authors", key["scoring"]["command"]),
                          ("subset", key["scoring"]["subset_command"].replace("{subset}", ev.SUBSET_RELPATH))):
            val, tail, err = ev._rescore(picked=[], repo=ws / "repo", key={**key, "scoring": {**key["scoring"], "command": cmd}},
                                         target=target, candidates_root=cfg["paths"]["candidates_root"],
                                         work_root=work, sandbox_cfg=cfg["sandbox"], eval_cfg=cfg["evaluation"],
                                         run_name=f"{run_id}_{name}", extra_files=files)
            tails[name] = (val, [l for l in tail.splitlines() if ":" in l or "," in l][-5:], err)
            print(f"{name} scorer on full set:", tails[name])
        checks.append(("subset scorer output == read_scores.py output on the full set",
                       tails["authors"][1] == tails["subset"][1] and tails["authors"][0] == tails["subset"][0] == 4.43))

        # 3. stratified subset with out-of-scope rows, scored on its own denominators
        run_id2 = f"keycheck_N27_{uuid.uuid4().hex[:6]}"
        run_dir2 = ROOT / "runs" / run_id2
        started2 = time.time() - 1
        ws2 = Path(build_workspace(target, cfg["paths"]["candidates_root"], work, run_id2, paper_text=False)["workspace"])
        spec = TargetSpec("N27", target, workspace=ws2, run_dir=run_dir2, percent_override=args.percent)
        extra = spec.followup({"model": MODEL}, None, lambda q: "", print)
        sel = set(load_subset_ids(run_dir2))
        exp = write_logs(ws2, meta, sel, extra_out_of_scope=25)["expected"]
        result_file(ws2, exp)
        v2 = evaluate(workspace=ws2, run_dir=run_dir2 / "evaluation", answer_key=key, run_started_epoch=started2,
                      scope=extra["scope"], scope_ids=load_subset_ids(run_dir2), **common)
        print("subset:", json.dumps({k: v2.to_dict()[k] for k in ("status", "recomputed_value", "n_scored",
                                                                 "coverage", "notes")}), "expected", exp,
              "strata", extra["scope"].get("strata"))
        checks.append((f"{args.percent:g} % subset recomputed = independent value {exp}",
                       v2.recomputed_value is not None and abs(v2.recomputed_value - exp) < 1e-9
                       and v2.coverage == 1.0 and v2.n_scored == len(sel) and not v2.claim_mismatch
                       and any("25 rows outside the selected examples" in n for n in v2.notes)))

    for name, ok in checks:
        print(("PASS  " if ok else "FAIL  ") + name)
    print("KEY CHECK PASSED" if all(ok for _, ok in checks) else "KEY CHECK FAILED")


if __name__ == "__main__":
    main()
