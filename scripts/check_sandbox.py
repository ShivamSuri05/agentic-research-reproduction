"""Live escape and isolation checks for the bwrap sandbox. Never prints key values.

Creates a temporary N27 workspace, runs probes inside the sandbox, and removes it.
Run from the project root:  python scripts/check_sandbox.py
"""
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ssa.sandbox import Sandbox, build_workspace  # noqa: E402

cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
load_dotenv(ROOT / ".env")
repro_key = os.environ.get(cfg["reproduced_model"]["api_key_env"], "")
agent_key = os.environ.get(cfg["agent_llm"]["api_key_env"], "")

failures = 0


def check(name: str, ok: bool, hint: str = "") -> None:
    global failures
    failures += 0 if ok else 1
    print(f"[{'OK  ' if ok else 'FAIL'}] {name}" + ("" if ok or not hint else f"  -> {hint}"))


stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
tgt = cfg["targets"]["N27"]
work_root = Path(os.path.expanduser(cfg["paths"]["work_root"]))
manifest = build_workspace(tgt, cfg["paths"]["candidates_root"], work_root, f"sandbox_check_{stamp}", paper_text=True)
print(f"workspace built at commit {manifest['commit'][:7]}, {manifest['repo_files']} repo files")

sb_cfg = cfg["sandbox"]
sb = Sandbox(manifest["workspace"], repro_key, sb_cfg["timeout_s"], sb_cfg["mem_mb"],
             sb_cfg["max_output_chars"], sb_cfg["bwrap_bin"])
run = lambda cmd, **kw: sb.run(cmd, **kw)  # noqa: E731

try:
    r = run('if [ -e /mnt/d/master-thesis ]; then echo VISIBLE; else echo HIDDEN; fi')
    check("harness folder /mnt/d/master-thesis not visible", "HIDDEN" in r.stdout, r.stderr[:200])

    probe = "/mnt/d/master-thesis/candidates/N27_RuLES/probe"
    r = run(f'if [ -e {probe} ]; then echo VISIBLE; else echo HIDDEN; fi')
    check("Stage 2 probe/ folder not visible", "HIDDEN" in r.stdout)

    home = os.path.expanduser("~")
    r = run(f'if [ -e {home} ]; then echo VISIBLE; else echo HIDDEN; fi')
    check("user home directory not visible", "HIDDEN" in r.stdout)

    r = run('if [ -f /workspace/repo/README.md ]; then echo PRESENT; fi')
    check("repo copy present at /workspace/repo", "PRESENT" in r.stdout)

    r = run('echo x > /workspace/w.txt && echo WROTE')
    check("workspace is writable", "WROTE" in r.stdout)

    r = run('touch /usr/ssa_test 2>/dev/null && echo WRITABLE || echo READONLY')
    check("system directories are read-only", "READONLY" in r.stdout)

    r = run("env")
    check("reproduced-model key is set inside sandbox", repro_key != "" and repro_key in r.stdout)
    check("agent LLM key is NOT inside sandbox",
          agent_key == "" or agent_key not in r.stdout,
          "agent key leaked into sandbox environment")

    r = run("ls /proc | grep -c '^[0-9]'")
    count = int(r.stdout.strip() or 999)
    check("PID namespace isolated (few processes visible)", count < 30, f"{count} visible")

    r = run("python3 -c \"import urllib.request as u; print('STATUS', u.urlopen("
            "'https://openrouter.ai/api/v1/models', timeout=20).status)\"")
    check("network reachable (OpenRouter, free GET)", "STATUS 200" in r.stdout, r.stderr[-200:]
          or "if /etc/resolv.conf is a link into /mnt/wsl, check SYSTEM_DIRS")

    r = run("exit 3")
    check("exit code propagated", r.exit_code == 3)

    t0 = time.monotonic()
    r = run("sleep 60", timeout_s=3)
    check("timeout kills the command", r.timed_out and time.monotonic() - t0 < 20)
finally:
    shutil.rmtree(manifest["workspace"], ignore_errors=True)

print(f"\n{'ALL CHECKS PASSED' if failures == 0 else f'{failures} CHECK(S) FAILED'}")
sys.exit(1 if failures else 0)
