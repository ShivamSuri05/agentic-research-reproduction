"""Reads spend/limit for both OpenRouter keys. Free GET, never prints keys."""
import os
import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ssa.cost_meter import KeyUsageClient  # noqa: E402

cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
load_dotenv(ROOT / ".env")
base = cfg["cost"]["openrouter_base_url"]

for role, env in (("agent", cfg["agent_llm"]["api_key_env"]),
                  ("repro", cfg["reproduced_model"]["api_key_env"])):
    try:
        u = KeyUsageClient(os.environ[env], base).usage()
        print(f"[OK  ] {role:5} key: label={u['label']!r} usage=${u['usage']:.4f} "
              f"limit={u['limit']} remaining={u['limit_remaining']}")
        if u["limit"] is None:
            print(f"[WARN] {role} key has no spending limit; set one in OpenRouter as a hard budget cap")
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] {role} key: {type(exc).__name__}: {exc}")
