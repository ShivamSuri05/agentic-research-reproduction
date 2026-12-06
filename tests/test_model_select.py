from ssa.model_select import clean_candidates, clean_model_name, select_target_model


class Recorder:
    def __init__(self):
        self.records = []

    def log(self, event_type, payload):
        self.records.append((event_type, payload))


def test_clean_names_markers_whitespace_and_duplicates():
    got = clean_candidates([
        {"model": "  MythoMax-L2-13b∗\n  ", "source": " Table\n3 ", "reported_value": "RuLES\n4.43"},
        {"model": "mythomax-l2-13b*", "source": "Table 3", "reported_value": "duplicate"},
        {"model": "Other†", "source": "Table 4"},
    ])
    assert got == [
        {"model": "MythoMax-L2-13b", "source": "Table 3", "reported_value": "RuLES 4.43"},
        {"model": "Other", "source": "Table 4", "reported_value": ""},
    ]


def test_clean_name_joins_hyphen_line_breaks():
    assert clean_model_name("MythoMax-\nL2-13b") == "MythoMax-L2-13b"
    assert clean_model_name("MythoMax- \r\n  L2-13b∗") == "MythoMax-L2-13b"
    assert clean_model_name("Llama 2\n70B") == "Llama 2 70B"
    assert clean_candidates([{"model": "MythoMax-\nL2-13b", "source": "T3"},
                             {"model": "MythoMax-L2-13b", "source": "T3"}]) == [
        {"model": "MythoMax-L2-13b", "source": "T3", "reported_value": ""}]


def test_interactive_valid_number_and_route_only_in_result():
    logger, state, shown = Recorder(), {}, []
    answers = iter(["2"])
    result = select_target_model(
        [
            {"model": "GPT-X", "source": "Table 2", "reported_value": "1.2"},
            {"model": "MythoMax-L2-13b", "source": "Table 3", "reported_value": "RuLES 4.43"},
        ], state, logger, routes={"mythomax-l2-13b": "OpenRouter route, provider Parasail"},
        ask=lambda prompt: next(answers), out=shown.append,
    )
    assert "User selected: MythoMax-L2-13b" in result
    assert "Use the name 'MythoMax-L2-13b' as the model identifier in output paths and logs." in result
    assert "Serving route (use only this): OpenRouter route, provider Parasail" in result
    assert state["target_model"]["model"] == "MythoMax-L2-13b"
    event, payload = logger.records[0]
    assert event == "checkpoint" and payload["name"] == "target_model"
    assert payload["options"][1]["reported_value"] == "RuLES 4.43"
    assert payload["n_candidates"] == 2 and payload["source"] == "user"
    assert any("agent found 2 candidates" in line for line in shown)


def test_interactive_reprompts_then_manual_model():
    logger, state = Recorder(), {}
    answers = iter(["bad", "m", "  MythoMax-\nL2-13b†  "])
    shown = []
    result = select_target_model(
        [{"model": "Other", "source": "Table 1"}], state, logger,
        ask=lambda prompt: next(answers), out=shown.append,
    )
    assert "MythoMax-L2-13b" in result
    assert state["target_model"]["model"] == "MythoMax-L2-13b"
    assert state["target_model"]["source"] == "user-entered"
    assert any("invalid input" in line for line in shown)


def test_second_selection_call_does_not_prompt_or_change():
    logger, state = Recorder(), {}
    first = select_target_model([{"model": "A", "source": "Table 1"}], state, logger,
                                ask=lambda _: "1", out=lambda *_: None)
    second = select_target_model([{"model": "B", "source": "Table 2"}], state, logger,
                                 ask=lambda _: (_ for _ in ()).throw(AssertionError("prompted twice")),
                                 out=lambda *_: None)
    assert "A" in first and second == "Target already selected: A. Do not change it."
    assert len(logger.records) == 1


def test_cli_override_matched_and_unmatched():
    logger, state = Recorder(), {}
    result = select_target_model(
        [{"model": "MythoMax-L2-13b*", "source": "Table 3", "reported_value": "4.43"}],
        state, logger, override=" mythomax-l2-13b ", out=lambda *_: None,
    )
    assert "CLI selected: MythoMax-L2-13b" in result
    assert state["target_model"]["matched"] is True
    assert logger.records[0][1]["source"] == "cli"

    logger, state = Recorder(), {}
    select_target_model([], state, logger, override="New Model", out=lambda *_: None)
    assert state["target_model"]["model"] == "New Model"
    assert state["target_model"]["matched"] is False
    assert logger.records[0][1]["matched"] is False


def test_no_route_is_not_added_to_agent_facing_text():
    result = select_target_model([{"model": "A", "source": "Table 1"}], {}, Recorder(),
                                 override="A", routes={}, out=lambda *_: None)
    assert "Serving route" not in result


def test_agent_facing_text_is_model_and_mode_neutral_and_has_seven_tools():
    from ssa.prompts import SYSTEM_PROMPT, build_task_card
    from ssa.tools import TOOL_SCHEMAS

    card = build_task_card(paper_id="N27", paper_pdf="p.pdf", env_notes=["note"],
                           max_steps=5, wall_clock_min=15)
    for text in (SYSTEM_PROMPT, card):
        low = text.lower()
        assert "select_target_model" in text
        for banned in ("mythomax", "gpt-", "completions", "template", "stop string", "parasail"):
            assert banned not in low, banned
    assert len(TOOL_SCHEMAS) == 7

COND_TARGET = {
    "model_aliases": {"Model A (16K)": ["model-a-16k"]},
    "serving_routes": {"Model A (16K)": {"text": "route-a"}},
    "subset": {"n_examples": 100, "seed": 3},
    "answer_keys": {"Model A (16K)": [
        {"condition": "Table 2, Index 0", "reported_value": "70.0%", "paper_value": 70.0},
        {"condition": "Table 2, Index 1", "reported_value": "50.0%", "paper_value": 50.0}]},
}


def test_condition_and_scope_prompts_after_model_choice(tmp_path):
    import json

    from ssa.target_spec import TargetSpec, load_subset_indices, sample_indices

    spec = TargetSpec("X1", COND_TARGET, workspace=tmp_path / "ws", run_dir=tmp_path / "run")
    state, shown = {}, []
    answers = iter(["1", "9", "2", "abc", "0", "25"])      # model, bad/ok condition, bad/bad/ok percent
    text = select_target_model([{"model": "model-a-16k", "source": "Table 2"}], state, Recorder(),
                               routes=spec.routes(), followup=spec.followup,
                               ask=lambda _: next(answers), out=shown.append)
    assert "Target result: Table 2, Index 1, reported 50.0%." in text
    assert "random subset of 25 of 100 examples (25%, seed 3)" in text
    assert "/workspace/.ssa/subset.json" in text
    assert text.endswith("Serving route (use only this): route-a")     # found via the alias
    assert sum("invalid input" in line for line in shown) == 3
    ws_idx = json.loads((tmp_path / "ws" / ".ssa" / "subset.json").read_text())["indices"]
    assert ws_idx == load_subset_indices(tmp_path / "run") == sample_indices(100, 25, 3)
    assert len(ws_idx) == 25 and ws_idx == sorted(set(ws_idx))
    assert state["target_model"]["condition"]["label"] == "Table 2, Index 1"
    assert state["target_model"]["scope"]["n_selected"] == 25
    assert spec.answer_key_for("MODEL-A-16K", "Table 2, Index 1")["paper_value"] == 50.0


def test_full_scope_writes_no_subset_and_single_key_target_asks_nothing(tmp_path):
    from ssa.target_spec import TargetSpec

    spec = TargetSpec("X1", COND_TARGET, workspace=tmp_path, run_dir=tmp_path,
                      condition_override="1", percent_override=100)
    extra = spec.followup({"model": "Model A (16K)"}, None, input, print)
    assert extra["scope"]["type"] == "full" and not (tmp_path / "subset.json").exists()
    assert extra["agent_text"].endswith("Run scope (chosen by the user): all examples.")

    n27 = TargetSpec("N27", {"answer_keys": {"MythoMax-L2-13b": {"paper_value": 4.43}}})
    never = lambda _: (_ for _ in ()).throw(AssertionError("prompted"))  # noqa: E731
    assert n27.followup({"model": "mythomax-l2-13b"}, None, never, print)["agent_text"] == ""
    assert n27.answer_key_for("MythoMax-L2-13b")["paper_value"] == 4.43


def test_output_text_reaches_the_agent_for_a_target_without_subset():
    from ssa.target_spec import TargetSpec

    never = lambda _: (_ for _ in ()).throw(AssertionError("prompted"))  # noqa: E731
    t = {"answer_keys": {"M": {"paper_value": 1.0}}, "output_text": "Write outputs to out/<model>/."}
    extra = TargetSpec("X1", t).followup({"model": "M"}, None, never, print)
    assert extra["agent_text"] == " Write outputs to out/<model>/."
    assert extra["checkpoint_steps"][-1]["via"] == "not_configured"


def test_every_paper_shows_and_logs_the_result_and_scope_steps():
    from ssa.target_spec import TargetSpec

    single = {"answer_keys": {"Model B": {"paper_value": 4.43, "target": {"table_ref": "Table 3, row 117"}}},
              "serving_routes": {"Model B": {"text": "route-b"}}}
    never = lambda _: (_ for _ in ()).throw(AssertionError("prompted"))  # noqa: E731
    shown, logger, state = [], Recorder(), {}
    text = select_target_model([{"model": "Model B", "source": "Table 3"}], state, logger,
                               routes=single["serving_routes"],
                               followup=TargetSpec("X1", single).followup,
                               ask=lambda _: "1", out=shown.append)
    assert any("only configured result for Model B: Table 3, row 117, paper value 4.43" in s for s in shown)
    assert any("Run scope: full run (this paper defines no subset unit)" in s for s in shown)
    cps = [p for t, p in logger.records if t == "checkpoint"]
    assert [c["name"] for c in cps] == ["target_model", "target_condition", "target_scope"]
    assert (cps[1]["via"], cps[1]["source"], cps[1]["n_options"]) == ("single_configured", "harness", 1)
    assert (cps[2]["via"], cps[2]["answer"], cps[2]["source"]) == ("not_configured", 100.0, "harness")
    # agent-facing text and the stored choice are unchanged by the extra steps
    assert "Target result" not in text and "Run scope" not in text
    assert "checkpoint_steps" not in state["target_model"] and "scope" not in state["target_model"]
    assert TargetSpec("X1", single).followup({"model": "Model B"}, None, never, print)["agent_text"] == ""

    # unconfigured model: the step is still shown and logged
    shown, logger = [], Recorder()
    select_target_model([{"model": "Other", "source": "T"}], {}, logger, override="Other",
                        followup=TargetSpec("X1", {}).followup, out=shown.append)
    assert any("no configured result for this model" in s for s in shown)
    assert [p.get("via") for t, p in logger.records if t == "checkpoint"][1:] == ["none_configured", "not_configured"]


def test_chosen_result_and_scope_are_logged_with_their_source(tmp_path):
    from ssa.target_spec import TargetSpec

    spec = TargetSpec("X1", COND_TARGET, workspace=tmp_path / "ws", run_dir=tmp_path / "run")
    answers, logger = iter(["1", "2", "25"]), Recorder()
    select_target_model([{"model": "model-a-16k", "source": "Table 2"}], {}, logger,
                        followup=spec.followup, ask=lambda _: next(answers), out=lambda *_: None)
    cps = [p for t, p in logger.records if t == "checkpoint"]
    assert [c["name"] for c in cps] == ["target_model", "target_condition", "target_scope"]
    assert (cps[1]["answer"], cps[1]["via"], cps[1]["source"], cps[1]["n_options"]) == (
        "Table 2, Index 1", "list", "user", 2)
    assert (cps[2]["answer"], cps[2]["via"], cps[2]["n_selected"]) == (25.0, "user", 25)


def test_combined_agent_name_resolves_and_unknown_name_is_never_skipped(tmp_path):
    from ssa.target_spec import TargetSpec

    target = {**COND_TARGET, "model_aliases": {
        "Model A (16K)": ["model-a-16k", "model-a-16k-0613", "vendor/model-a-16k"], "Model A": ["model-a-0613"]},
        "answer_keys": {**COND_TARGET["answer_keys"], "Model A": [{"condition": "T", "paper_value": 1.0}]}}
    spec = TargetSpec("X1", target)
    # the N32 pilot name: two names in one string; must not fall back to the shorter 'Model A'
    assert spec.resolve("Model A (16K) (model-a-16k-0613)") == "Model A (16K)"
    assert spec.resolve("Model A (16K, June)") is None
    assert spec.resolve("Model A (16K, June)", "vendor/model-a-16k") == "Model A (16K)"

    spec = TargetSpec("X1", target, run_dir=tmp_path, percent_override=100)
    shown, answers = [], iter(["x", "1", "2"])           # bad, map to model 1, condition 2
    extra = spec.followup({"model": "Model A (16K, June)"}, None, lambda _: next(answers), shown.append)
    assert any("does not match a configured model" in s for s in shown)
    assert extra["canonical_model"] == "Model A (16K)"
    assert extra["condition"]["label"] == "Table 2, Index 1"
    assert "Generate outputs only for this result's condition." in extra["agent_text"]


def test_id_pool_subset_gives_ids_and_writes_file_even_at_100_percent(tmp_path):
    import json

    from ssa.target_spec import TargetSpec, load_subset_ids, load_subset_indices, load_target

    (tmp_path / "pool.json").write_text(json.dumps({"ids": [10, 20, 30, 40]}))
    cfg = {"paths": {"answer_keys_dir": str(tmp_path)},
           "targets": {"X1": {"subset": {"ids_file": "pool.json", "seed": 1}}}}
    target = load_target(cfg, "X1")
    for pct, n in ((50, 2), (100, 4)):
        run = tmp_path / f"run{pct}"
        extra = TargetSpec("X1", target, run_dir=run, percent_override=pct).followup(
            {"model": "m"}, None, input, print)
        ids = load_subset_ids(run)
        assert len(ids) == n and set(ids) <= {10, 20, 30, 40} and load_subset_indices(run) is None
        assert 'field "ids"' in extra["agent_text"] and extra["scope"]["pool_file"] == "pool.json"
