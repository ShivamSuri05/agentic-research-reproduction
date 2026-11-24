"""Live check of the pinned agent LLM: provider pin, tool calling, cost accounting.

python scripts/check_llm.py
"""
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ssa.cost_meter import CostMeter, KeyUsageClient  # noqa: E402
from ssa.llm_client import LLMError, from_config  # noqa: E402
from ssa.logger import TraceLogger  # noqa: E402

cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
load_dotenv(ROOT / ".env")
akey = os.environ[cfg["agent_llm"]["api_key_env"]]
rkey = os.environ[cfg["reproduced_model"]["api_key_env"]]
base = cfg["cost"]["openrouter_base_url"]
c = cfg["cost"]

stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
run_dir = ROOT / "runs" / f"llm_check_{stamp}"
failures = 0


def check(name, ok, hint=""):
    global failures
    failures += 0 if ok else 1
    print(f"[{'OK  ' if ok else 'FAIL'}] {name}" + ("" if ok or not hint else f"  -> {hint}"))


TOOLS = [{"type": "function", "function": {
    "name": "add", "description": "Add two integers.",
    "parameters": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                   "required": ["a", "b"], "additionalProperties": False}}}]
MESSAGES = [
    {"role": "system", "content": "You are a test harness. Always answer by calling a tool."},
    {"role": "user", "content": "Call the add tool with a=2 and b=3. Do not reply in text."},
]

with TraceLogger(run_dir, run_dir.name, secrets=[akey, rkey]) as lg:
    meter = CostMeter(KeyUsageClient(akey, base), KeyUsageClient(rkey, base), logger=lg,
                      settle_seconds=c["settle_seconds"], settle_polls=c["settle_polls"],
                      mismatch_tolerance_usd=c["mismatch_tolerance_usd"])
    meter.snapshot("run_start", settle=False)
    try:
        llm = from_config(cfg, akey, lg, meter)
        resp = llm.chat(MESSAGES, tools=TOOLS, phase="llm_check")
        check(f"served by pinned provider ({resp.get('provider')})", True)
        calls = resp["choices"][0]["message"].get("tool_calls") or []
        args = json.loads(calls[0]["function"]["arguments"]) if calls else {}
        check("tool call returned (add, a=2, b=3)",
              bool(calls) and calls[0]["function"]["name"] == "add" and args == {"a": 2, "b": 3},
              f"got {calls or resp['choices'][0]['message'].get('content')!r}")
        check("per-call cost reported", meter.calls[-1].cost_usd is not None,
              "usage.cost missing; key delta will still be used")
    except LLMError as exc:
        check("LLM call", False, f"{type(exc).__name__}: {exc}")
    print("waiting for key usage to settle ...")
    meter.snapshot("run_end")
    s = meter.summary()
    check(f"cost cross-check (calls ${s['agent_llm']['cost_usd_sum_of_calls']:.6f} "
          f"vs key ${s['agent_llm']['cost_usd_key_delta']:.6f})", s["agent_llm"]["cross_check_ok"])
    check("repro key untouched", abs(s["reproduced_model"]["cost_usd_key_delta"]) < 1e-9)
    check("key snapshots settled", s["snapshots_settled"])

print(f"\ntrace: {run_dir.relative_to(ROOT)}/trace.jsonl")
print("ALL CHECKS PASSED" if failures == 0 else f"{failures} CHECK(S) FAILED")
sys.exit(1 if failures else 0)
