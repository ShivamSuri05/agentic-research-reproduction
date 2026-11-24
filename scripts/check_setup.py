"""Batch 1 setup check: config, keys, target paths, commit, system tools, sandbox.

Makes no API calls and never prints key values.
Run from the project root:  python scripts/check_setup.py
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
results = {"ok": 0, "warn": 0, "fail": 0}


def report(status: str, msg: str) -> None:
    results[status] += 1
    print(f"[{status.upper():4}] {msg}")


def git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)


def main() -> int:
    # 1. Config
    cfg_path = ROOT / "config.yaml"
    try:
        cfg = yaml.safe_load(cfg_path.read_text())
        report("ok", "config.yaml parsed")
    except Exception as exc:  # noqa: BLE001
        report("fail", f"config.yaml could not be parsed: {exc}")
        return 1

    # 2. API keys (presence only)
    load_dotenv(ROOT / ".env")
    agent_env = cfg["agent_llm"]["api_key_env"]
    repro_env = cfg["reproduced_model"]["api_key_env"]
    for env in (agent_env, repro_env):
        report("ok" if os.getenv(env) else "fail", f"{env} {'is set' if os.getenv(env) else 'is empty in .env'}")
    if os.getenv(agent_env) and os.getenv(agent_env) == os.getenv(repro_env):
        report("warn", "Same key used for agent and reproduced model: costs will be separated by subtraction")

    # 3. Agent provider pin
    if not cfg["agent_llm"]["provider"]["order"]:
        report("warn", "agent_llm.provider.order is empty (to be set in batch 6)")

    # 4. Targets: paper, repo, commit, clean tree
    cand_root = Path(cfg["paths"]["candidates_root"])
    for tid, t in cfg["targets"].items():
        base = cand_root / t["candidate_dir"]
        pdfs = list((base / t["paper_dir"]).glob("*.pdf"))
        report("ok" if pdfs else "fail", f"{tid}: paper PDF {'found: ' + pdfs[0].name if pdfs else 'not found'}")

        repo = base / t["repo_dir"]
        head = git(repo, "rev-parse", "HEAD")
        if head.returncode != 0:
            report("fail", f"{tid}: git error in {repo}: {head.stderr.strip()}")
            continue
        sha = head.stdout.strip()
        report("ok" if sha.startswith(t["commit"]) else "fail", f"{tid}: HEAD {sha[:7]} (expected {t['commit']})")

        dirty = git(repo, "status", "--porcelain").stdout.strip()
        report("ok" if not dirty else "fail", f"{tid}: source-code tree {'clean' if not dirty else 'has changes'}")

        if (base / "probe").exists():
            report("ok", f"{tid}: probe/ exists (sandbox must hide it)")

    # 5. System tools
    for tool in ("git", "bwrap", "pdftotext"):
        report("ok" if shutil.which(tool) else "fail", f"tool '{tool}' {'found' if shutil.which(tool) else 'missing'}")

    # 6. Sandbox smoke test (unprivileged namespaces)
    if shutil.which("bwrap"):
        r = subprocess.run(
            ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "true"],
            capture_output=True, text=True,
        )
        report("ok" if r.returncode == 0 else "fail",
               "bwrap sandbox works" if r.returncode == 0 else f"bwrap failed: {r.stderr.strip()}")

    # 7. Workspace location
    work = Path(os.path.expanduser(cfg["paths"]["work_root"]))
    work.mkdir(parents=True, exist_ok=True)
    if str(work).startswith("/mnt/"):
        report("warn", f"work_root {work} is on the Windows mount (slow)")
    else:
        report("ok", f"work_root {work} is on the WSL disk")

    # 8. Python
    report("ok" if sys.version_info[:2] == (3, 12) else "warn", f"Python {sys.version.split()[0]}")

    print(f"\nSummary: {results['ok']} ok, {results['warn']} warn, {results['fail']} fail")
    return 1 if results["fail"] else 0


if __name__ == "__main__":
    sys.exit(main())
