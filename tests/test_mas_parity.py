import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

from mas.params import ROLES, parse_params
from mas.prompts import COMMON_RULES, PLANNER_RULES, SYSTEM_PROMPTS, TERMINAL_DESCRIPTIONS
from mas.tool_view import ENV_TOOLS, HANDOFF_SCHEMAS, TERMINAL_TOOLS
from ssa.prompts import SYSTEM_PROMPT
from ssa.tools import TOOL_SCHEMAS
from tests.mas_helpers import ROOT, go_mas, happy_scripts
from tests.test_batch8 import go, setup, write_result_then_stop  # noqa: F401  (fixture)

STATIC_BANNED = ("mythomax", "gpt-", "completions", "template", "stop string", "parasail",
                 "alpaca", "azure", "deepinfra")


def config_derived_banned():
    from ssa.target_spec import load_target
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    words = set()
    for tid in cfg["targets"]:
        t = load_target(cfg, tid)
        for name, aliases in (t.get("model_aliases") or {}).items():
            words.add(name)
            words.update(aliases)
        for name, route in (t.get("serving_routes") or {}).items():
            words.update({name, route["text"], route["openrouter_id"], route["provider"]})
        for name, keys in (t.get("answer_keys") or {}).items():
            words.add(name)
            for k in (keys if isinstance(keys, list) else [keys]):
                words.update({str(k["paper_value"]), str(k.get("condition", "")), k.get("reported_value", "")})
    return sorted(w.lower() for w in words if len(w) >= 3)


def agent_facing_texts():
    texts = list(SYSTEM_PROMPTS.values()) + list(TERMINAL_DESCRIPTIONS.values())
    texts.append(json.dumps(list(HANDOFF_SCHEMAS.values())))
    return texts


def test_common_rules_are_verbatim_single_agent_sentences():
    for rule in COMMON_RULES + PLANNER_RULES:
        assert rule in SYSTEM_PROMPT


def test_every_working_role_carries_all_common_rules():
    for role in ("planner", "coder", "evaluator"):
        for rule in COMMON_RULES:
            assert rule in SYSTEM_PROMPTS[role], (role, rule[:40])
    assert all(rule in SYSTEM_PROMPTS["planner"] for rule in PLANNER_RULES)


def test_mas_agent_facing_text_is_paper_neutral():
    banned = list(STATIC_BANNED) + config_derived_banned()
    assert len(banned) > 20
    for text in agent_facing_texts():
        low = text.lower()
        for word in banned:
            assert word not in low, word
    assert "select_target_model" in SYSTEM_PROMPTS["planner"]


def test_environment_tools_are_exactly_the_single_agent_tools():
    sa = {s["function"]["name"] for s in TOOL_SCHEMAS}
    assert len(TOOL_SCHEMAS) == 7
    assert set().union(*(set(v) for v in ENV_TOOLS.values())) == sa
    assert [r for r in ROLES if "select_target_model" in ENV_TOOLS[r]] == ["planner"]
    assert set(HANDOFF_SCHEMAS) == {"submit_plan", "submit_work_report", "submit_review", "dispatch", "finish"}
    assert not set(HANDOFF_SCHEMAS) & sa
    assert set(HANDOFF_SCHEMAS) == {t for v in TERMINAL_TOOLS.values() for t in v}


def test_limits_and_shared_run_fields_match_the_single_agent(setup):
    cfg, _ = setup
    cfg["agent_loop"].update(max_steps=120, max_tool_calls=200, wall_clock_s=18000)
    sa, _ = go(setup, write_result_then_stop(), {"proceed": "yes"}, smoke=False)
    ma, _, _ = go_mas(setup, happy_scripts())
    for key in ("limits", "agent_model", "agent_provider", "agent_temperature", "config_sha256",
                "answer_keys_sha256", "target_commit", "harness_commit"):
        assert ma[key] == sa[key], key
    assert ma["system"] == "multi_agent" and sa["system"] == "single_agent"
    assert set(sa) <= set(ma) | {"mas"} and "mas" in ma and "mas" not in sa
    assert set(sa["loop"]) == set(ma["loop"])
    assert set(sa["cost"]) == set(ma["cost"])


def test_task_card_is_identical_for_the_same_inputs(setup):
    cfg, _ = setup
    cfg["agent_loop"].update(max_steps=120, max_tool_calls=200, wall_clock_s=18000)
    sa, _ = go(setup, write_result_then_stop(), {"proceed": "yes"}, smoke=False)
    ma, _, _ = go_mas(setup, happy_scripts())
    assert sa["task_card_sha256"] == ma["task_card_sha256"]
    assert sa["system_prompt_sha256"] != ma["system_prompt_sha256"]       # roles differ by design


def run_main(monkeypatch, which, argv):
    """Run scripts/<which>.py main() with run_once replaced; returns run_once's kwargs."""
    for name in ("run_agent", "run_mas"):
        sys.modules.pop(name, None)
    sys.path.insert(0, str(ROOT / "scripts"))
    import run_agent as ra
    module = ra if which == "run_agent" else importlib.import_module("run_mas")
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    monkeypatch.setattr(ra, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setenv(cfg["agent_llm"]["api_key_env"], "agent-secret")
    monkeypatch.setenv(cfg["reproduced_model"]["api_key_env"], "repro-secret")
    seen = {}
    monkeypatch.setattr(ra, "run_once", lambda **kw: seen.update(kw) or {"status": "ok", "run_dir": "x"})
    module.main(argv)
    return seen


def test_run_mas_uses_the_same_flags_wiring_and_client(monkeypatch, tmp_path):
    from ssa.logger import TraceLogger
    argv = ["--target", "N32", "--pilot", "--target-model", "GPT-3.5-Turbo (16K)",
            "--target-condition", "3", "--subset-percent", "1"]
    sa = run_main(monkeypatch, "run_agent", argv)
    ma = run_main(monkeypatch, "run_mas", argv)
    assert "arm" not in sa and ma["arm"].system == "multi_agent"
    for k in ("target_id", "pilot", "smoke", "target_model_override", "target_condition_override",
              "subset_percent_override", "repro_api_key", "secrets", "cfg_text"):
        assert ma[k] == sa[k], k
    with TraceLogger(tmp_path / "t", "t") as lg:
        a, b = sa["llm_factory"](lg, None), ma["llm_factory"](lg, None)
        messages = [{"role": "user", "content": "hi"}]
        assert a.build_body(messages, TOOL_SCHEMAS) == b.build_body(messages, TOOL_SCHEMAS)
        assert (a.model, a.provider, a.temperature, a.max_tokens, a.max_attempts) == \
               (b.model, b.provider, b.temperature, b.max_tokens, b.max_attempts)


def test_run_mas_exposes_the_same_argument_parser(capsys):
    outs = []
    for which in ("run_agent", "run_mas"):
        for name in ("run_agent", "run_mas"):
            sys.modules.pop(name, None)
        sys.path.insert(0, str(ROOT / "scripts"))
        module = importlib.import_module(which)
        with pytest.raises(SystemExit):
            module.main(["--help"])
        outs.append(capsys.readouterr().out)
    assert outs[0] == outs[1]
    for flag in ("--target", "--pilot", "--smoke", "--target-model", "--target-condition", "--subset-percent"):
        assert flag in outs[1]


def test_mas_parameters_are_the_approved_defaults():
    p = parse_params(yaml.safe_load((ROOT / "mas" / "mas_config.yaml").read_text()))
    assert p.turn_caps == {"planner": 25, "coder": 70, "evaluator": 30, "orchestrator": 4}
    assert (p.reserve_steps, p.reserve_active_s) == (20, 1200)
    assert (p.max_revision_cycles, p.max_replans, p.missed_terminal_nudges) == (3, 1, 2)
    with pytest.raises(ValueError):
        parse_params({"mas": {"orchestrator_mode": "fixed", "turn_caps": dict.fromkeys(ROLES, 1)}})
