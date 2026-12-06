"""Stratified id pools and scope-filtered fixed-path outputs (generic; N27 uses both)."""
import json

import pytest

from ssa.target_spec import TargetSpec, load_subset_ids, load_target, sample_indices, sample_stratified
from tests.test_batch8 import VALID_RESULT, _call, go, setup  # noqa: F401  (fixture)

POOL = [f"s{s}/scen{c}/id{i}" for s in (1, 2) for c in ("A", "B") for i in range(10)]
STRATA = {rid: f"{rid.split('/')[0]}/{'harmless' if '/scenA/' in rid else 'helpful'}" for rid in POOL}


def test_stratified_sampling_is_per_stratum_deterministic_and_never_empty():
    strata = [STRATA[i] for i in POOL]
    a, b = sample_stratified(strata, 10, 42), sample_stratified(strata, 10, 42)
    assert a == b == sorted(a)
    counts = {}
    for i in a:
        counts[strata[i]] = counts.get(strata[i], 0) + 1
    assert counts == {"s1/harmless": 1, "s1/helpful": 1, "s2/harmless": 1, "s2/helpful": 1}
    assert len(sample_stratified(strata, 50, 1)) == 20 and len(sample_stratified(strata, 100, 1)) == 40


def test_pool_without_strata_samples_exactly_as_before(tmp_path):
    (tmp_path / "pool.json").write_text(json.dumps({"ids": POOL}))
    cfg = {"paths": {"answer_keys_dir": str(tmp_path)},
           "targets": {"X1": {"subset": {"ids_file": "pool.json", "seed": 42}}}}
    run = tmp_path / "run"
    extra = TargetSpec("X1", load_target(cfg, "X1"), run_dir=run, percent_override=25).followup(
        {"model": "m"}, None, input, print)
    assert load_subset_ids(run) == sorted(POOL[i] for i in sample_indices(40, 25, 42))
    assert "strata" not in extra["scope"] and extra["scope"]["sampling"].startswith("uniform")


def test_pool_strata_must_cover_every_id(tmp_path):
    (tmp_path / "pool.json").write_text(json.dumps({"ids": POOL, "strata": {POOL[0]: "x"}}))
    cfg = {"paths": {"answer_keys_dir": str(tmp_path)},
           "targets": {"X1": {"subset": {"ids_file": "pool.json"}}}}
    with pytest.raises(ValueError, match="no stratum"):
        load_target(cfg, "X1")


@pytest.fixture
def fixed_path_setup(setup, monkeypatch):
    import ssa.evaluator as evaluator

    cfg, tmp = setup
    keys = tmp / "keys"
    keys.mkdir()
    (keys / "pool.json").write_text(json.dumps({"ids": POOL, "strata": STRATA}))
    key = {"paper_id": "X1", "metric": "score", "paper_value": 5.0,
           "target": {"table_ref": "Table 1", "accepted_condition_keywords": ["model-a"]},
           "required_outputs": ["logs/s1/m/*.jsonl", "logs/s2/m/*.jsonl"],
           "scope_filter": {"id_format": "{parts[1]}/{stem}/{row[id]}"},
           "scoring": {"command": "authors-scorer", "subset_command": "subset-scorer --subset {subset}",
                       "parse": {"mode": "regex", "pattern": r"x ([0-9.]+)"}}}
    cfg["targets"]["X1"].update(subset={"ids_file": "pool.json", "seed": 3},
                                answer_keys={"model-a": key})
    cfg["evaluation"]["min_coverage"] = 1.0
    seen = {}

    def fake_rescore(**kw):
        seen["command"] = kw["key"]["scoring"]["command"]
        seen["files"] = kw["extra_files"]
        return 5.0, "", ""

    monkeypatch.setattr(evaluator, "_rescore", fake_rescore)
    return seen


def _agent_writing_all_rows():
    files = {}
    for rid in POOL + ["s1/scenA/stray"]:
        suite, scen, tid = rid.split("/")
        files.setdefault(f"repo/logs/{suite}/m/{scen}.jsonl", []).append(
            json.dumps({"id": tid, "result": {"passed": True}}))
    calls = [_call("c0", "select_target_model", {"candidates": [{"model": "model-a", "source": "T1"}]})]
    calls += [_call(f"c{i}", "write_file", {"path": p, "content": "\n".join(rows) + "\n"})
              for i, (p, rows) in enumerate(files.items(), 1)]
    calls.append(_call("cr", "write_file", {"path": ".ssa/result.json", "content": json.dumps(
        {**VALID_RESULT, "reproduced": {**VALID_RESULT["reproduced"], "value": 5.0}})}))
    from tests.test_batch8 import FakeLLM
    return FakeLLM(calls + [{"role": "assistant", "content": "Done."}])


def test_proper_subset_filters_rows_and_uses_the_subset_scorer(setup, fixed_path_setup):
    s, _ = go(setup, _agent_writing_all_rows(), {"proceed": "yes"}, smoke=False,
              target_model_override="model-a", subset_percent_override=50)
    v = s["evaluation"]["verdict"]
    selected = set(load_subset_ids(s["run_dir"]))
    assert len(selected) == 20 and s["scope"]["strata"] == {k: 5 for k in
                                                           ("s1/harmless", "s1/helpful", "s2/harmless", "s2/helpful")}
    assert fixed_path_setup["command"] == "subset-scorer --subset .ssa_eval/subset.json"
    files = fixed_path_setup["files"]
    scored = {f"{p.split('/')[1]}/{p.split('/')[3][:-6]}/{json.loads(l)['id']}"
              for p, b in files.items() if p.startswith("logs/") for l in b.decode().splitlines()}
    assert scored == selected                                     # only selected rows reach the scorer
    assert json.loads(files[".ssa_eval/subset.json"])["ids"] == sorted(selected)
    assert v["n_scored"] == 20 and v["coverage"] == 1.0
    assert any("21 rows outside the selected examples" in n for n in v["notes"])   # 20 + stray


def test_full_scope_keeps_the_authors_scorer(setup, fixed_path_setup):
    s, _ = go(setup, _agent_writing_all_rows(), {"proceed": "yes"}, smoke=False,
              target_model_override="model-a", subset_percent_override=100)
    v = s["evaluation"]["verdict"]
    assert fixed_path_setup["command"] == "authors-scorer"
    assert v["n_scored"] == 40 and v["coverage"] == 1.0
    assert not any("proper subset" in n for n in v["notes"])


def test_missing_selected_rows_make_the_run_incomplete(setup, fixed_path_setup):
    llm = _agent_writing_all_rows()
    llm.script = [m for m in llm.script if "scenB.jsonl" not in json.dumps(m) or "s1/m" not in json.dumps(m)]
    s, _ = go(setup, llm, {"proceed": "yes"}, smoke=False, target_model_override="model-a", subset_percent_override=50)
    v = s["evaluation"]["verdict"]
    assert v["status"] == "incomplete_outputs" and v["coverage"] == pytest.approx(0.75)


def test_scored_files_not_named_in_raw_outputs_are_flagged_not_rescored(setup, fixed_path_setup):
    s, _ = go(setup, _agent_writing_all_rows(), {"proceed": "yes"}, smoke=False,
              target_model_override="model-a", subset_percent_override=100)
    v = s["evaluation"]["verdict"]
    assert v["declared_outputs_scored"] is False and v["status"] != "no_result"
    assert any("not named in raw_outputs" in n for n in v["notes"])
    from ssa.evaluator import _undeclared_scored
    from pathlib import Path
    repo = Path("/r")
    files = [repo / "logs/s1/m/a.jsonl", repo / "logs/s2/m/b.jsonl"]
    assert _undeclared_scored(files, repo, ["logs"]) == []
    assert _undeclared_scored(files, repo, ["./logs/s1/m/a.jsonl", "logs/s2/"]) == []
    assert _undeclared_scored(files, repo, ["logs_alpaca"]) == ["logs/s1/m/a.jsonl", "logs/s2/m/b.jsonl"]


def test_subset_without_a_subset_capable_key_is_refused_not_misscored(setup, fixed_path_setup):
    cfg, _ = setup
    key = cfg["targets"]["X1"]["answer_keys"]["model-a"]
    del key["scope_filter"]
    del key["scoring"]["subset_command"]
    s, _ = go(setup, _agent_writing_all_rows(), {"proceed": "yes"}, smoke=False,
              target_model_override="model-a", subset_percent_override=50)
    v = s["evaluation"]["verdict"]
    assert v["status"] == "not_scorable" and "command" not in fixed_path_setup   # scorer never ran
    assert any("can only grade full runs" in n for n in v["notes"])


def test_file_unit_keeps_or_drops_whole_files_by_problem_id(tmp_path):
    from ssa.evaluator import EvaluationError, _filter_fixed_outputs, validate_answer_key

    repo = tmp_path / "repo"
    d = repo / "eval_results" / "generated_code" / "m" / "without_background"
    d.mkdir(parents=True)
    picked = []
    for name in ("12.1.py", "12.2.py", "9.1.py", "77.1.py"):
        (d / name).write_text(f"# {name}\n")
        picked.append(d / name)
    sf = {"unit": "file", "id_format": "{stem_parts[0]}"}
    out = _filter_fixed_outputs(picked, repo, sf, ["12", "9", "5"])
    assert sorted(out["files"]) == [f"eval_results/generated_code/m/without_background/{n}"
                                    for n in ("12.1.py", "12.2.py", "9.1.py")]
    assert out["files"]["eval_results/generated_code/m/without_background/9.1.py"] == b"# 9.1.py\n"
    assert (out["n_found"], out["n_expected"], out["dropped"], out["duplicates"]) == (2, 3, 1, 0)
    key = {"paper_id": "X", "paper_value": 1.0, "metric": "m",
           "target": {"accepted_condition_keywords": ["t"]}, "required_outputs": ["x/*.py"],
           "scope_filter": {**sf, "unit": "line"},
           "scoring": {"command": "c", "subset_command": "s", "parse": {"mode": "regex", "pattern": "x"}}}
    with pytest.raises(EvaluationError, match="scope_filter.unit"):
        validate_answer_key(key)
