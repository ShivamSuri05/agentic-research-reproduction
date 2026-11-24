"""List OpenRouter providers serving the configured agent model, and save a snapshot.

python scripts/list_providers.py
"""
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import httpx
import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
load_dotenv(ROOT / ".env")
model = cfg["agent_llm"]["model"]
base = cfg["cost"]["openrouter_base_url"].rstrip("/")
key = os.environ[cfg["agent_llm"]["api_key_env"]]

r = httpx.get(f"{base}/models/{model}/endpoints", headers={"Authorization": f"Bearer {key}"}, timeout=30)
r.raise_for_status()
data = r.json().get("data", {})
eps = data.get("endpoints", [])
if not eps:
    sys.exit(f"no endpoints returned for {model}")

stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d")
snap_dir = ROOT / "snapshots"
snap_dir.mkdir(exist_ok=True)
snap = snap_dir / f"providers_{model.replace('/', '_').replace(':', '_')}_{stamp}.json"
snap.write_text(json.dumps(data, indent=2), encoding="utf-8")


def per_m(x):
    try:
        return float(x) * 1e6
    except (TypeError, ValueError):
        return float("nan")


rows = []
for e in eps:
    params = e.get("supported_parameters") or []
    rows.append({
        "pin": e.get("tag") or str(e.get("provider_name", "")).lower(),
        "provider": e.get("provider_name"),
        "quant": e.get("quantization") or "?",
        "ctx": e.get("context_length"),
        "max_out": e.get("max_completion_tokens"),
        "in": per_m((e.get("pricing") or {}).get("prompt")),
        "out": per_m((e.get("pricing") or {}).get("completion")),
        "tools": "tools" in params,
        "uptime": e.get("uptime_last_30m"),
        "status": e.get("status"),
    })
rows.sort(key=lambda x: (not x["tools"], x["in"] + x["out"]))

print(f"model: {model}   ({len(rows)} endpoints)   snapshot: {snap.relative_to(ROOT)}\n")
print(f"{'pin as':24} {'provider':18} {'quant':7} {'ctx':>8} {'max_out':>8} "
      f"{'$in/M':>7} {'$out/M':>7} {'tools':>5} {'uptime':>7}")
for x in rows:
    up = f"{x['uptime']:.1f}" if isinstance(x["uptime"], (int, float)) else "-"
    print(f"{x['pin']:24} {str(x['provider'])[:18]:18} {x['quant']:7} {str(x['ctx']):>8} "
          f"{str(x['max_out']):>8} {x['in']:7.3f} {x['out']:7.3f} {'yes' if x['tools'] else 'NO':>5} {up:>7}")
