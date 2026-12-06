"""N17 (SciCode) scorer helper, run inside the harness's scoring sandbox from the repo root.

Fidelity: the count comes from the authors' unmodified `test_code()` in
eval/scripts/test_generated_code.py. Two things differ from running that script directly:
  1. Gold problems come from a frozen copy of the HF test split (.ssa_eval/scicode_test.jsonl)
     instead of a live `load_dataset` call (the authors' `read_from_hf_dataset` is replaced
     in the module namespace; the rows are identical to the paper-era problem file).
  2. The per-step test scripts are executed in parallel *before* `test_code()` runs, with the
     authors' own rule (`python <script>`, check=True, timeout=1800 s -> pass / fail / time out),
     and written to the log files that `test_code()` already reads instead of re-running a step.
     `test_code()` then rebuilds the scripts and counts from those logs. `--authors-only` skips
     step 2 (sequential, as in the repo) and is used by scripts/check_n17_key.py to show that
     both paths give the same count.
The test data file must be at eval/data/test_data.h5 (copied in by the harness).
"""
import argparse
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CODE_ROOT = Path("eval_results", "generated_code")
BG = "without_background"
STEP_NUM = 288
PREWRITTEN = {"13.6", "62.1", "76.3"}    # supplied by the authors (eval/data), not generated or scored


def load_frozen(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def model_dirs():
    return sorted(d.parent.name for d in CODE_ROOT.glob(f"*/{BG}") if d.is_dir() and any(d.glob("*.py")))


def build_scripts(data, code_dir, tmp_dir):
    """Same script text as the authors' test_code() (eval/scripts/test_generated_code.py)."""
    idx = {p["problem_id"]: i for i, p in enumerate(data)}
    scripts = []
    for file_path in code_dir.iterdir():
        if not file_path.is_file():
            continue
        file_id, file_step = file_path.stem.split(".")[0], file_path.stem.split(".")[1]
        content = data[idx[file_id]]
        step_id = content["sub_steps"][int(file_step) - 1]["step_number"]
        test_lst = content["sub_steps"][int(file_step) - 1]["test_cases"]
        assert_file = Path(tmp_dir, f"{step_id}.py")
        with open(assert_file, "w", encoding="utf-8") as f:
            f.write(file_path.read_text(encoding="utf-8"))
            f.write("""

from scicode.parse.parse import process_hdf5_to_tuple

""")
            f.write(f"targets = process_hdf5_to_tuple('{step_id}', {len(test_lst)})" + "\n")
            for i in range(len(test_lst)):
                f.write(f"target = targets[{i}]\n\n")
                for line in test_lst[i].split("\n"):
                    f.write(line + "\n")
        scripts.append(assert_file)
    return scripts


def run_script(script_path):
    """The authors' run_script(): 0 pass, 1 fail, 2 time out."""
    try:
        subprocess.run(["python", str(script_path)], check=True, capture_output=True,
                       text=True, timeout=1800)
        return 0
    except subprocess.CalledProcessError:
        return 1
    except subprocess.TimeoutExpired:
        return 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=".ssa_eval/scicode_test.jsonl")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--authors-only", action="store_true")
    ap.add_argument("--subset", default=None,
                    help="JSON with field ids (problem_id values): denominator = their generated steps")
    args = ap.parse_args()

    if not Path("eval/data/test_data.h5").is_file():
        sys.exit("eval/data/test_data.h5 missing")
    models = model_dirs()
    if len(models) != 1:
        sys.exit(f"expected exactly one model directory with code under {CODE_ROOT}/*/{BG}, found {models}")
    model = models[0]
    code_dir = CODE_ROOT / model / BG
    data = load_frozen(args.data)

    spec = importlib.util.spec_from_file_location("tgc", "eval/scripts/test_generated_code.py")
    tgc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tgc)
    tgc.read_from_hf_dataset = lambda split="test": data if split == "test" else sys.exit("test split only")

    log_dir, out_dir = Path(".ssa_eval/logs"), Path(".ssa_eval/results")
    if not args.authors_only:
        logs = log_dir / model / BG
        logs.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            scripts = build_scripts(data, code_dir, tmp)
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                rets = list(ex.map(run_script, scripts))
            for s, r in zip(scripts, rets):
                (logs / f"{s.stem}.txt").write_text({0: "pass", 1: "fail", 2: "time out"}[r])
        print(f"pre-run: {len(scripts)} scripts, pass {rets.count(0)}, fail {rets.count(1)}, "
              f"time out {rets.count(2)}")

    tgc.test_code(model, "test", CODE_ROOT, log_dir, out_dir, False)
    summary = Path(out_dir, f"{model}_{BG}.txt").read_text(encoding="utf-8")
    m = re.search(r"correct steps: (\d+)/(\d+)", summary)
    steps, denom = int(m.group(1)), int(m.group(2))
    assert denom == STEP_NUM, denom
    if args.subset:
        # The authors' pass count with the selected problems' own denominator (equals 288 when
        # every problem is selected); selected steps without a code file count as not passed.
        selected = {str(i) for i in json.loads(Path(args.subset).read_text())["ids"]}
        denom = sum(1 for p in data if p["problem_id"] in selected
                    for s in p["sub_steps"] if s["step_number"] not in PREWRITTEN)
        print(f"subset: {len(selected)} problems, {denom} scored steps")
    print(f"model directory: {model}; generated step files: {sum(1 for _ in code_dir.glob('*.py'))}")
    print(f"SUBPROBLEM_PASS_AT_1_PCT: {100 * steps / denom:.6f}")


if __name__ == "__main__":
    main()
