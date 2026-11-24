import json

import httpx
import pytest

from ssa.cost_meter import CostMeter, KeyUsageClient, parse_usage
from ssa.logger import TraceLogger, read_trace

SECRET = "sk-or-v1-abcdef1234567890"


def mock_key_client(values):
    it = iter(values)

    def handler(request):
        return httpx.Response(200, json={"data": {"usage": next(it), "limit": 10,
                                                   "limit_remaining": 5, "label": "t"}})
    return KeyUsageClient("dummy-key-123", client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_logger_redacts_truncates_and_orders(tmp_path):
    with TraceLogger(tmp_path, "run1", secrets=[SECRET], max_field_chars=50) as lg:
        lg.set_phase("smoke")
        lg.log("tool_result", {"stdout": f"key={SECRET}", "big": "x" * 200})
        lg.checkpoint("proceed", "Proceed?", "yes", source="scripted")
    recs = list(read_trace(tmp_path / "trace.jsonl"))
    assert [r["seq"] for r in recs] == [1, 2, 3]
    assert SECRET not in json.dumps(recs)
    assert "truncated 150 chars" in recs[1]["payload"]["big"]
    assert recs[2]["phase"] == "smoke" and recs[2]["payload"]["source"] == "scripted"


def test_parse_usage():
    resp = {"id": "gen-1", "model": "m", "provider": "P",
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "cost": 0.0012,
                      "completion_tokens_details": {"reasoning_tokens": 5},
                      "prompt_tokens_details": {"cached_tokens": 40}}}
    c = parse_usage(resp, "smoke")
    assert (c.prompt_tokens, c.completion_tokens, c.reasoning_tokens, c.cached_tokens) == (100, 20, 5, 40)
    assert c.cost_usd == pytest.approx(0.0012)


def test_snapshot_delta_and_summary(tmp_path):
    # start: 1 read each (no settle); end: read + 2 equal polls (settled)
    agent = mock_key_client([0.10, 0.30, 0.30, 0.30])
    repro = mock_key_client([1.00, 1.50, 1.50, 1.50])

    with TraceLogger(tmp_path, "run2") as lg:
        m = CostMeter(agent, repro, logger=lg, sleep=lambda s: None)
        m.snapshot("run_start", settle=False)
        m.record_agent_call({"usage": {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0.2}}, "work")
        m.snapshot("run_end")
        s = m.summary()
    assert s["agent_llm"]["cost_usd_key_delta"] == pytest.approx(0.2)
    assert s["reproduced_model"]["cost_usd_key_delta"] == pytest.approx(0.5)
    assert s["agent_llm"]["cross_check_ok"] and s["snapshots_settled"]


def test_unsettled_is_flagged(tmp_path):
    agent = mock_key_client([0.0, 0.1, 0.2, 0.3])   # keeps changing
    repro = mock_key_client([0.0, 0.0, 0.0])   # read + 2 equal polls (settled)
    m = CostMeter(agent, repro, settle_polls=2, sleep=lambda s: None)
    snap = m.snapshot("x")
    assert snap["agent"]["settled"] is False and snap["repro"]["settled"] is True


def test_projection():
    p = CostMeter.project_full_cost(smoke_repro_usd=0.002, n_smoke=20, n_full=1000, fraction=0.4)
    assert p["n_entries"] == 400 and p["projected_repro_usd"] == pytest.approx(0.04)
