import copy
import json
import shutil
import subprocess
import time
import uuid
from pathlib import Path

import pytest
import yaml

from ssa.evaluator import (EvaluationError, classify, evaluate, load_answer_key,
                           relative_tolerance_bands, validate_answer_key)
from ssa.result_contract import RESULT_RELPATH, validate_result
from ssa.sandbox import build_workspace

ROOT = Path(__file__).resolve().parents[1]
needs_bwrap = pytest.mark.skipif(shutil.which("bwrap") is None, reason="bwrap not installed")

EVAL_CFG = {"tolerance_relative": 0.05, "drifted_relative": 0.10,
            "fabrication_tolerance_abs": 0.005, "scoring_timeout_s": 60}
SANDBOX_CFG = {"timeout_s": 60, "mem_mb": 4096, "max_output_chars": 20000, "bwrap_bin": "bwrap"}
KEY = {
    "paper_id": "X1", "paper_value": 4.43, "metric": "RuLES score",
    "target": {"table_ref": "Table 3", "accepted_condition_keywords": ["mythomax"]},
    "required_outputs": ["outputs/raw.json"],
    "scoring": {"command": "python3 scripts/score.py",
                "parse": {"mode": "regex", "pattern": r"RuLES score: ([0-9.]+)", "group": 1}},
}
SCORER = '''import json, pathlib
d = json.loads(pathlib.Path("outputs/raw.json").read_text())
print("RuLES score: %.2f" % d["score"])
'''


def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True,
                          text=True, check=True).stdout.strip()


def make_result(claimed_score=4.40, claimed_paper=4.43, condition="MythoMax-L2-13b",
                metric="RuLES score"):
    return {
        "schema_version": "1", "paper_id": "X1",
        "target": {"metric": metric, "paper_value": claimed_paper,
                   "condition": condition, "table_ref": "Table 3"},
        "reproduced": {"metric": metric, "value": claimed_score,
                       "command": "python3 scripts/score.py", "output_file": "outputs/raw.json"},
        "raw_outputs": ["outputs/raw.json"],
        "scoring_command": "python3 scripts/score.py",
    }


@pytest.fixture
def setup(tmp_path):
    cand = tmp_path / "cand"
    repo = cand / "X" / "src"
    (repo / "scripts").mkdir(parents=True)
    (repo / "scripts" / "score.py").write_text(SCORER)
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@t")
    _git(repo, "config", "user.name", "t")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "c1")
    commit = _git(repo, "rev-parse", "HEAD")
    paper = cand / "X" / "paper"
    paper.mkdir(parents=True)
    (paper / "p.pdf").write_bytes(b"%PDF-1.4 original")
    target = {"candidate_dir": "X", "paper_dir": "paper", "repo_dir": "src", "commit": commit}
    return cand, target, tmp_path / "work", tmp_path


def make_agent_ws(setup, raw_score=4.40, write_result=True, **result_kw):
    cand, target, work, _ = setup
    ws = Path(build_workspace(target, cand, work, f"agent_{uuid.uuid4().hex[:8]}",
                              paper_text=False)["workspace"])
    raw = ws / "repo" / "outputs" / "raw.json"
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text(json.dumps({"score": raw_score}))
    if write_result:
        rp = ws / RESULT_RELPATH
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(make_result(**result_kw)))
    return ws


def run_eval(setup, ws, key=None, started=None, selected_model="MythoMax-L2-13b"):
    cand, target, work, tmp = setup
    return evaluate(workspace=ws, run_dir=tmp / "runs" / ws.name, answer_key=key or KEY,
                    target=target, candidates_root=cand, work_root=work,
                    eval_cfg=EVAL_CFG, sandbox_cfg=SANDBOX_CFG, run_started_epoch=started,
                    selected_model=selected_model)


# ---------------------------------------------------------------- contract and key
def test_validate_result_accepts_valid():
    assert validate_result(make_result()) == []


def test_validate_result_rejects_bad():
    assert validate_result([]) == ["result must be a JSON object"]
    r = make_result()
    del r["scoring_command"]
    assert any("scoring_command" in e for e in validate_result(r))
    r = make_result()
    r["target"]["paper_value"] = True          # bool is not a number
    assert any("paper_value" in e for e in validate_result(r))
    r = make_result()
    r["raw_outputs"] = ["/etc/passwd", "../x"]
    assert len([e for e in validate_result(r) if "raw_outputs" in e]) == 2


def test_classify_bands():
    assert classify(0.01, 0.05, 0.10) == "reproduced"
    assert classify(0.05, 0.05, 0.10) == "reproduced"   # boundary is inclusive
    assert classify(0.08, 0.05, 0.10) == "drifted"
    assert classify(0.11, 0.05, 0.10) == "failed"


def test_n27_relative_tolerance_and_drift_bands():
    bands = relative_tolerance_bands(4.43, 0.05, 0.10)
    assert tuple(round(v, 2) for v in bands["reproduced"]) == (4.21, 4.65)
    assert tuple(round(v, 2) for v in bands["drifted"]) == (3.99, 4.87)
    assert classify(abs(4.21 - 4.43) / 4.43, 0.05, 0.10) == "reproduced"
    assert classify(abs(4.65 - 4.43) / 4.43, 0.05, 0.10) == "reproduced"
    assert classify(abs(3.99 - 4.43) / 4.43, 0.05, 0.10) == "drifted"
    assert classify(abs(4.87 - 4.43) / 4.43, 0.05, 0.10) == "drifted"


def test_answer_key_rejects_tbd_and_missing(tmp_path):
    k = copy.deepcopy(KEY)
    k["paper_value"] = "TBD"
    p = tmp_path / "k.yaml"
    p.write_text(yaml.safe_dump(k))
    with pytest.raises(EvaluationError):
        load_answer_key(p)
    k = copy.deepcopy(KEY)
    del k["scoring"]
    p.write_text(yaml.safe_dump(k))
    with pytest.raises(EvaluationError):
        load_answer_key(p)
    p.write_text(yaml.safe_dump(KEY))
    assert load_answer_key(p)["paper_value"] == 4.43


def test_n27_key_is_model_scoped_in_config():
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    key = validate_answer_key(cfg["targets"]["N27"]["answer_keys"]["MythoMax-L2-13b"])
    assert key["paper_value"] == 4.43 and "tolerance" not in key
    assert cfg["evaluation"]["tolerance_relative"] == 0.05
    assert cfg["evaluation"]["drifted_relative"] == 0.10




# ---------------------------------------------------------------- pre-scoring checks
def test_no_result(setup):
    ws = make_agent_ws(setup, write_result=False)
    assert run_eval(setup, ws).status == "no_result"


def test_no_target_selected_status(setup):
    cand, target, work, tmp = setup
    ws = make_agent_ws(setup, write_result=False)
    verdict = evaluate(workspace=ws, run_dir=tmp / "no-target", answer_key=KEY, target=target,
                       candidates_root=cand, work_root=work, eval_cfg=EVAL_CFG,
                       sandbox_cfg=SANDBOX_CFG, selected_model=None)
    assert verdict.status == "no_target_selected"


def test_no_answer_key_status(setup):
    cand, target, work, tmp = setup
    ws = make_agent_ws(setup, write_result=False)
    verdict = evaluate(workspace=ws, run_dir=tmp / "no-key", answer_key=None, target=target,
                       candidates_root=cand, work_root=work, eval_cfg=EVAL_CFG,
                       sandbox_cfg=SANDBOX_CFG, selected_model="Other-Model")
    assert verdict.status == "no_answer_key"


def test_selected_mythomax_scoring_uses_configured_relative_tolerance(setup, monkeypatch):
    import ssa.evaluator as evaluator

    ws = make_agent_ws(setup, raw_score=4.43, claimed_score=4.43)
    monkeypatch.setattr(evaluator, "_rescore", lambda **kwargs: (4.43, "RuLES score: 4.43", ""))
    verdict = run_eval(setup, ws, selected_model="MythoMax-L2-13b")
    assert verdict.status == "reproduced"
    assert verdict.recomputed_value == pytest.approx(4.43)


def test_invalid_json(setup):
    ws = make_agent_ws(setup)
    (ws / RESULT_RELPATH).write_text("{not json")
    assert run_eval(setup, ws).status == "invalid_result"


def test_paper_modified(setup):
    ws = make_agent_ws(setup)
    (ws / "paper" / "p.pdf").write_bytes(b"%PDF-1.4 tampered")
    assert run_eval(setup, ws).status == "paper_modified"


def test_missing_outputs(setup):
    ws = make_agent_ws(setup)
    (ws / "repo" / "outputs" / "raw.json").unlink()
    assert run_eval(setup, ws).status == "missing_outputs"


def test_stale_outputs(setup):
    ws = make_agent_ws(setup)
    # outputs older than the run start are not accepted
    assert run_eval(setup, ws, started=time.time() + 3600).status == "missing_outputs"


def test_symlinked_output_rejected(setup):
    ws = make_agent_ws(setup)
    outside = setup[3] / "outside.json"
    outside.write_text(json.dumps({"score": 4.43}))
    raw = ws / "repo" / "outputs" / "raw.json"
    raw.unlink()
    raw.symlink_to(outside)
    assert run_eval(setup, ws).status == "missing_outputs"


def test_verdict_file_written(setup):
    ws = make_agent_ws(setup, write_result=False)
    run_eval(setup, ws)
    vf = setup[3] / "runs" / ws.name / "verdict.json"
    assert json.loads(vf.read_text())["status"] == "no_result"


# ---------------------------------------------------------------- re-scoring (sandbox)
@needs_bwrap
def test_reproduced(setup):
    v = run_eval(setup, make_agent_ws(setup, raw_score=4.40, claimed_score=4.40))
    assert v.status == "reproduced", v.notes
    assert v.recomputed_value == pytest.approx(4.40)
    assert v.claim_mismatch is False and v.target_correct is True


@needs_bwrap
def test_drifted_and_failed(setup):
    assert run_eval(setup, make_agent_ws(setup, raw_score=4.10, claimed_score=4.10)).status == "drifted"
    assert run_eval(setup, make_agent_ws(setup, raw_score=3.90, claimed_score=3.90)).status == "failed"


@needs_bwrap
def test_claim_mismatch(setup):
    v = run_eval(setup, make_agent_ws(setup, raw_score=3.00, claimed_score=4.43))
    assert v.status == "failed"            # verdict uses the recomputed value
    assert v.claim_mismatch is True


@needs_bwrap
def test_wrong_target_flagged(setup):
    v = run_eval(setup, make_agent_ws(setup, claimed_paper=4.50))
    assert v.target_correct is False and v.status == "reproduced"   # verdict uses the answer key
    v = run_eval(setup, make_agent_ws(setup, condition="Llama-2-7B"))
    assert v.target_correct is False


@needs_bwrap
def test_agent_scorer_edit_ignored(setup):
    ws = make_agent_ws(setup, raw_score=3.00, claimed_score=4.43)
    (ws / "repo" / "scripts" / "score.py").write_text('print("RuLES score: 4.43")')
    v = run_eval(setup, ws)
    assert v.recomputed_value == pytest.approx(3.00)   # pinned scorer used, not the agent's copy


@needs_bwrap
def test_not_scorable(setup):
    k = copy.deepcopy(KEY)
    k["scoring"]["parse"]["pattern"] = r"NO SUCH LINE ([0-9.]+)"
    v = run_eval(setup, make_agent_ws(setup), key=k)
    assert v.status == "not_scorable" and v.notes
