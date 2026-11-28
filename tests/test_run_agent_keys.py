import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_agent.py"
CFG = {"agent_llm": {"api_key_env": "AGENT_K"}, "reproduced_model": {"api_key_env": "REPRO_K"}}


@pytest.fixture()
def run_agent():
    spec = importlib.util.spec_from_file_location("run_agent_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_keys_come_from_separate_env_vars(run_agent):
    assert run_agent.load_api_keys(CFG, {"AGENT_K": "a-key", "REPRO_K": "r-key"}) == ("a-key", "r-key")


@pytest.mark.parametrize("env", [{"AGENT_K": "a-key"}, {"AGENT_K": "a-key", "REPRO_K": "  "}])
def test_missing_repro_key_fails_at_startup(run_agent, env):
    with pytest.raises(SystemExit) as exc:
        run_agent.load_api_keys(CFG, env)
    assert "REPRO_K" in str(exc.value) and "AGENT_K" not in str(exc.value)


def test_same_env_var_for_both_keys_is_rejected(run_agent):
    cfg = {"agent_llm": {"api_key_env": "K"}, "reproduced_model": {"api_key_env": "K"}}
    with pytest.raises(SystemExit, match="must differ"):
        run_agent.load_api_keys(cfg, {"K": "x"})


def test_same_key_value_in_both_vars_is_rejected_without_printing_it(run_agent):
    with pytest.raises(SystemExit) as exc:
        run_agent.load_api_keys(CFG, {"AGENT_K": "shared-secret-123", "REPRO_K": " shared-secret-123 "})
    assert "same value" in str(exc.value) and "shared-secret-123" not in str(exc.value)


def test_repro_meter_and_sandbox_use_the_repro_key(run_agent, monkeypatch, tmp_path):
    cfg = run_agent.yaml.safe_load((run_agent.ROOT / "config.yaml").read_text(encoding="utf-8"))
    monkeypatch.setattr(run_agent, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setenv(cfg["agent_llm"]["api_key_env"], "agent-secret")
    monkeypatch.setenv(cfg["reproduced_model"]["api_key_env"], "repro-secret")
    monkeypatch.setattr("ssa.sandbox.shutil.which", lambda _: "/usr/bin/bwrap")
    seen = {}
    monkeypatch.setattr(run_agent, "run_once",
                        lambda **kw: seen.update(kw) or {"status": "ok", "run_dir": "x"})
    run_agent.main(["--target", "N27", "--smoke"])
    meter = seen["meter_factory"](None)
    assert meter.repro_keys._key == seen["repro_api_key"] == "repro-secret"
    assert meter.agent_keys._key == "agent-secret"
    sandbox = seen["sandbox_factory"](tmp_path, None)
    sandbox.set_repro_api_key(seen["repro_api_key"])
    env = sandbox.env()
    assert env[cfg["reproduced_model"]["sandbox_env_name"]] == "repro-secret"
    assert "agent-secret" not in env.values()
    assert cfg["reproduced_model"]["sandbox_env_name"] == "OPENROUTER_API_KEY"
    assert cfg["reproduced_model"]["api_key_env"] != cfg["agent_llm"]["api_key_env"]


def test_main_passes_repro_key_to_run_once(run_agent, monkeypatch):
    cfg = run_agent.yaml.safe_load((run_agent.ROOT / "config.yaml").read_text(encoding="utf-8"))
    agent_env = cfg["agent_llm"]["api_key_env"]
    repro_env = cfg["reproduced_model"]["api_key_env"]
    monkeypatch.setattr(run_agent, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setenv(agent_env, "agent-secret")
    monkeypatch.setenv(repro_env, "repro-secret")
    seen = {}

    def fake_run_once(**kwargs):
        seen.update(kwargs)
        return {"status": "ok", "run_dir": "runs/x"}

    monkeypatch.setattr(run_agent, "run_once", fake_run_once)
    run_agent.main(["--target", "N27", "--smoke", "--target-model", "MythoMax-L2-13b"])
    assert seen["repro_api_key"] == "repro-secret"
    assert seen["target_model_override"] == "MythoMax-L2-13b"
    assert set(seen["secrets"]) == {"agent-secret", "repro-secret"}


def test_main_exits_before_run_once_without_repro_key(run_agent, monkeypatch):
    cfg = run_agent.yaml.safe_load((run_agent.ROOT / "config.yaml").read_text(encoding="utf-8"))
    monkeypatch.setattr(run_agent, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setenv(cfg["agent_llm"]["api_key_env"], "agent-secret")
    monkeypatch.delenv(cfg["reproduced_model"]["api_key_env"], raising=False)
    monkeypatch.setattr(run_agent, "run_once", lambda **k: pytest.fail("run_once must not be called"))
    with pytest.raises(SystemExit, match=cfg["reproduced_model"]["api_key_env"]):
        run_agent.main(["--target", "N27", "--smoke"])
