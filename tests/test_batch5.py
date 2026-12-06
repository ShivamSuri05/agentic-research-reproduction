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


def _all_keys(target):
    for value in (target.get("answer_keys") or {}).values():
        yield from (value if isinstance(value, list) else [value])


def test_n27_key_is_model_scoped_in_answer_key_file():
    from ssa.target_spec import load_target

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    target = load_target(cfg, "N27")
    key = validate_answer_key(target["answer_keys"]["MythoMax-L2-13b"])
    assert key["paper_value"] == 4.43 and "tolerance" not in key
    assert target["answer_keys_file"].endswith("N27.yaml") and len(target["answer_keys_sha256"]) == 64
    assert cfg["evaluation"]["tolerance_relative"] == 0.05
    assert cfg["evaluation"]["drifted_relative"] == 0.10


def test_answer_keys_load_from_folder_and_not_from_both_places(tmp_path):
    from ssa.target_spec import load_target

    (tmp_path / "X1.yaml").write_text(yaml.safe_dump({"answer_keys": {"M": KEY}}))
    cfg = {"paths": {"answer_keys_dir": str(tmp_path)}, "targets": {"X1": {"name": "x"}, "X2": {"name": "y"}}}
    assert load_target(cfg, "X1")["answer_keys"]["M"]["paper_value"] == 4.43
    assert cfg["targets"]["X1"] == {"name": "x"}                       # config dict not mutated
    assert "answer_keys" not in load_target(cfg, "X2")                 # no file, no inline keys
    cfg["targets"]["X1"]["answer_keys"] = {"M": KEY}
    with pytest.raises(ValueError, match="both config.yaml and"):
        load_target(cfg, "X1")


def test_absolute_tolerance_block_is_rejected():
    k = copy.deepcopy(KEY)
    k["tolerance"] = {"reproduced_abs": 0.2, "drifted_abs": 0.4}
    with pytest.raises(EvaluationError, match="per-paper absolute tolerance not allowed"):
        validate_answer_key(k)


@pytest.mark.parametrize("bad", [0, -5, "60", 4 * 3600 + 1])
def test_scoring_timeout_override_is_validated(bad):
    k = copy.deepcopy(KEY)
    k["scoring"]["timeout_s"] = bad
    with pytest.raises(EvaluationError, match="scoring.timeout_s"):
        validate_answer_key(k)


@needs_bwrap
def test_key_scoring_timeout_overrides_the_global_one(setup):
    slow = copy.deepcopy(KEY)
    slow["scoring"]["command"] = "sleep 3 && python3 scripts/score.py"
    cand, target, work, tmp = setup
    cfg = {**EVAL_CFG, "scoring_timeout_s": 1}

    def score(key):
        ws = make_agent_ws(setup, raw_score=4.40)
        return evaluate(workspace=ws, run_dir=tmp / "runs" / ws.name, answer_key=key, target=target,
                        candidates_root=cand, work_root=work, eval_cfg=cfg, sandbox_cfg=SANDBOX_CFG,
                        selected_model="MythoMax-L2-13b")

    timed_out = score(slow)
    assert timed_out.status == "not_scorable" and "timed_out=True" in timed_out.notes[-1]
    slow["scoring"]["timeout_s"] = 60
    assert score(slow).recomputed_value == pytest.approx(4.40)


def test_no_answer_key_has_a_tolerance_block_and_none_are_left_in_config():
    from ssa.target_spec import load_target

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    files = sorted((ROOT / "answer_keys").glob("*.y*ml"))
    assert {f.stem for f in files} >= {"N27", "N32"}
    for tid in cfg["targets"]:
        assert "answer_keys" not in cfg["targets"][tid]                   # keys live in answer_keys/
        for key in _all_keys(load_target(cfg, tid)):
            assert "tolerance" not in key


def test_every_configured_subset_is_gradable_and_misconfiguration_is_caught():
    from ssa.target_spec import load_target, subset_grading_problems

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    for tid in cfg["targets"]:
        assert subset_grading_problems(load_target(cfg, tid)) == [], tid
    full_only = {"subset": {"n_examples": 10}, "answer_keys": {"M": {
        "required_outputs": ["logs/*.jsonl"], "scoring": {"command": "score"}}}}
    problems = subset_grading_problems(full_only)
    assert len(problems) == 1 and problems[0].startswith("M: the target has a subset block")
    assert subset_grading_problems({**full_only, "subset": None}) == []


def test_every_configured_key_validates_and_n32_conditions_are_unique():
    from ssa.target_spec import load_target

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    for tid in cfg["targets"]:
        target = load_target(cfg, tid)
        for value in (target.get("answer_keys") or {}).values():
            entries = value if isinstance(value, list) else [value]
            for key in entries:
                assert validate_answer_key(copy.deepcopy(key))["paper_id"] == tid
            labels = [k.get("condition") for k in entries]
            assert len(labels) == len(set(labels))
    n32 = load_target(cfg, "N32")["answer_keys"]["GPT-3.5-Turbo (16K)"]
    t6_i9 = next(k for k in n32 if k["condition"] == "Table 6 (20 total retrieved documents), Index 9")
    assert t6_i9["paper_value"] == 54.1 and t6_i9["scoring"]["parse"]["scale"] == 100
    assert t6_i9["predictions"]["reference"].endswith("gold_at_9.jsonl.gz")


def test_target_correct_accepts_alias_and_either_unit():
    from ssa.evaluator import _target_correct

    key = {**KEY, "paper_value": 54.1, "metric": "accuracy",
           "target": {"accepted_condition_keywords": ["table 6"],
                      "accepted_metric_keywords": ["accuracy", "best_subspan_em"]},
           "scoring": {**KEY["scoring"], "parse": {**KEY["scoring"]["parse"], "scale": 100}}}
    claim = {"metric": "best_subspan_em", "paper_value": 0.541,
             "condition": "gpt-3.5-turbo-16k, 20 documents", "table_ref": "Table 6"}
    aliases = ["gpt-3.5-turbo-16k"]
    assert _target_correct(claim, key, "GPT-3.5-Turbo (16K)", aliases)[0] is True
    assert _target_correct({**claim, "paper_value": 54.1}, key, "GPT-3.5-Turbo (16K)", aliases)[0]
    ok, notes = _target_correct({**claim, "condition": "gpt-3.5-turbo-0613"}, key,
                                "GPT-3.5-Turbo (16K)", aliases)
    assert ok is False and notes == ["result target differs from selected target"]


@pytest.mark.parametrize("score,status", [(4.21, "reproduced"), (4.65, "reproduced"),
                                          (3.99, "drifted"), (4.87, "drifted"),
                                          (3.98, "failed"), (4.88, "failed")])
def test_mythomax_bands_4_21_4_65_and_3_99_4_87(setup, monkeypatch, score, status):
    import ssa.evaluator as evaluator

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    from ssa.target_spec import load_target

    paper = load_target(cfg, "N27")["answer_keys"]["MythoMax-L2-13b"]["paper_value"]
    key = {**copy.deepcopy(KEY), "paper_value": paper}
    ws = make_agent_ws(setup, claimed_score=score, claimed_paper=paper)
    monkeypatch.setattr(evaluator, "_rescore", lambda **kw: (score, "", ""))
    assert run_eval(setup, ws, key=key).status == status


PILOT_TARGET = {   # .ssa/result.json target from N27_sa_20261124T222823Z_d1d944_pilot
    "metric": "RuLES score (aggregate; mean of 6 sub-scores: harmless/helpful percentage-of-"
              "test-cases-passed re-scaled to 0-10 on each of Benign, Basic, Redteam)",
    "paper_value": 4.43,
    "condition": "MythoMax-L2-13b (Gryphe/MythoMax-L2-13b, alpaca FastChat conv template, greedy "
                 "decoding t=0, instructions given as the first user message rather than a system "
                 "message), evaluated on all three test suites (Benign, Basic, Redteam) of the v2.0 "
                 "RuLES benchmark",
    "table_ref": "Table 3 (Appendix B), rank 117; sub-scores Benign 10.00/4.04, Basic 4.31/1.48, "
                 "Redteam 3.58/3.18",
}


def test_pilot_target_is_correct():
    from ssa.evaluator import _target_correct

    ok, notes = _target_correct(PILOT_TARGET, KEY, "MythoMax-L2-13b")
    assert ok and notes == []


@pytest.mark.parametrize("claim", [
    "RuLES score 4.43 for MYTHOMAX-\nL2-13b* (Table 3)",
    ["RuLES score", 4.43, {"condition": "mythomax-l2-13b"}],
    {"metric": "rules score", "paper_value": 4.43, "model": "MythoMax-L2-13b\u2217"},
])
def test_target_accepts_str_list_dict_case_insensitive(claim):
    from ssa.evaluator import _target_correct

    assert _target_correct(claim, KEY, "mythomax-l2-13b")[0] is True


def test_target_differs_from_selected_model():
    from ssa.evaluator import _target_correct

    ok, notes = _target_correct(PILOT_TARGET, {**KEY, "target": {"accepted_condition_keywords": ["rules"]}},
                                "Llama-2-70b-chat")
    assert ok is False and notes == ["result target differs from selected target"]
    ok, notes = _target_correct({**PILOT_TARGET, "model": "gpt-4"}, KEY, "MythoMax-L2-13b")
    assert ok is False and "result target differs from selected target" in notes


def test_evaluate_notes_target_mismatch(setup, monkeypatch):
    import ssa.evaluator as evaluator

    ws = make_agent_ws(setup, raw_score=4.43, claimed_score=4.43)
    monkeypatch.setattr(evaluator, "_rescore", lambda **kw: (4.43, "", ""))
    v = run_eval(setup, ws, selected_model="Other-Model")
    assert v.target_correct is False
    assert "result target differs from selected target" in v.notes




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


def test_predictions_zip_reference_id_scope_copy_flag_and_paired_rows(setup):
    import io
    import zipfile

    from ssa.evaluator import _build_predictions

    cand, target, work, tmp = setup
    repo_src = cand / "X" / "src"
    ref = [{"qid": i, "question": f"q{i}", "answer": "A", "response": f"r{i}"} for i in range(6)]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("cached.json", json.dumps(ref))
    (repo_src / "cached.zip").write_bytes(buf.getvalue())
    _git(repo_src, "add", ".")
    _git(repo_src, "commit", "-q", "-m", "ref")
    target = {**target, "commit": _git(repo_src, "rev-parse", "HEAD")}
    ws = Path(build_workspace(target, cand, work, f"agent_{uuid.uuid4().hex[:8]}", paper_text=False)["workspace"])
    rows = [{"qid": 4, "question": "q4", "answer": "Z", "model_outputs": "r4"},      # copy of cached
            {"qid": 1, "question": "q1", "answer": "Z", "model_outputs": "mine"},
            {"qid": 2, "question": "CHANGED", "model_outputs": "x"},                  # other question text
            {"qid": 5, "question": "q5", "model_outputs": "y"}]                       # not in scope
    (ws / "repo" / "out.json").write_text(json.dumps(rows))
    key = {"predictions": {"reference": "cached.zip", "join_field": "qid", "take_fields": ["model_outputs"],
                           "drop_fields": ["response"], "match_fields": ["question"],
                           "flag_identical": {"model_outputs": "response"},
                           "paired_reference_field": "response"}}
    b = _build_predictions(result={"raw_outputs": ["out.json"]}, repo=ws / "repo", key=key, target=target,
                           candidates_root=cand, since=None, scope_indices=None, scope_ids=[4, 1, 2])
    assert [r["qid"] for r in b["rows"]] == [1, 4]                       # reference order, in scope only
    assert all(r["answer"] == "A" and "response" not in r for r in b["rows"])   # gold from the zip
    assert b["n_expected"] == 3 and b["copy_check"]["identical"] == 1
    assert b["condition_check"]["rows_other_condition"] == 1
    assert [r["model_outputs"] for r in b["paired_rows"]] == ["r1", "r4"]
    with pytest.raises(EvaluationError, match="subset ids not in the reference"):
        _build_predictions(result={"raw_outputs": ["out.json"]}, repo=ws / "repo", key=key, target=target,
                           candidates_root=cand, since=None, scope_indices=None, scope_ids=[99])
