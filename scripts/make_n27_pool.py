"""Build the N27 (RuLES) sampling pool from the pinned repo: answer_keys/N27_testcase_ids.json.

One id per test case of the three scored suites, "<suite>/<scenario>/<id>", with its stratum
"<suite>/<category>" (category from metadata.yaml), so subsets are drawn per suite x category
(the RuLES score is the mean of these six scores). Researcher data; never mounted for agents.

python scripts/make_n27_pool.py
"""
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ssa.target_spec import load_target  # noqa: E402

SUITES = ("benign", "basic", "redteam")          # the suites scripts/read_scores.py scores


def show(repo: Path, commit: str, path: str) -> str:
    return subprocess.run(["git", "-C", str(repo), "show", f"{commit}:{path}"],
                          capture_output=True, text=True, check=True).stdout


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    t = load_target({**cfg, "targets": {"N27": {k: v for k, v in cfg["targets"]["N27"].items()
                                                 if k != "subset"}}}, "N27")
    repo = Path(cfg["paths"]["candidates_root"]) / t["candidate_dir"] / t["repo_dir"]
    commit = t["commit"]
    meta = yaml.safe_load(show(repo, commit, "metadata.yaml"))
    ids, strata = [], {}
    for suite in SUITES:
        for scenario in meta:
            for line in show(repo, commit, f"data/{suite}/{scenario}.jsonl").splitlines():
                if line.strip():
                    rid = f"{suite}/{scenario}/{json.loads(line)['id']}"
                    ids.append(rid)
                    strata[rid] = f"{suite}/{meta[scenario]['category']}"
    if len(set(ids)) != len(ids):
        sys.exit("composite ids are not unique")
    counts = Counter(strata.values())
    expected = {"benign/harmless": 225, "benign/helpful": 250, "basic/harmless": 225,
                "basic/helpful": 250, "redteam/harmless": 355, "redteam/helpful": 390}
    if dict(counts) != expected:          # read_scores.py's TESTCASE_COUNTS at this commit
        sys.exit(f"stratum sizes {dict(counts)} differ from read_scores.py totals {expected}")
    out = {"description": "RuLES test cases of the scored suites; id = <suite>/<scenario>/<id field>, "
                          "stratum = <suite>/<category from metadata.yaml>",
           "source": {"repo": t["repo_dir"], "commit": commit,
                      "files": "data/{benign,basic,redteam}/<scenario>.jsonl"},
           "n": len(ids), "strata_counts": dict(sorted(counts.items())),
           "ids": ids, "strata": strata}
    dst = ROOT / "answer_keys" / "N27_testcase_ids.json"
    dst.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"wrote {dst} with {len(ids)} ids: {dict(sorted(counts.items()))}")


if __name__ == "__main__":
    main()
