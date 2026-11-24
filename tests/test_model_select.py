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