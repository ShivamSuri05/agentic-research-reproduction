"""Sandboxed tool execution for the agent (bubblewrap on WSL Ubuntu).

What a sandboxed command can see:
  /usr, /bin, /sbin, /lib, /lib64, /etc   read-only (tools, CA certificates)
  /mnt/wsl                                read-only (WSL DNS config, if present)
  /workspace                              read-write (this run's repo and paper copies)
  /tmp (also $HOME)                       private tmpfs, discarded after the run
What it cannot see: /mnt/d (harness, .env, probe/), the user's home directory,
and other runs' workspaces. Only the reproduced-model key is passed in.
Network is ON (MythoMax API and package index), so this is a file and environment
sandbox, not a network sandbox.
"""
from __future__ import annotations

import hashlib
import io
import json  # noqa: F401  (kept for callers that serialise manifests)
import os
import resource
import shutil
import signal
import subprocess
import tarfile
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SYSTEM_DIRS = ["/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc", "/mnt/wsl"]
WS_IN_SANDBOX = "/workspace"


class SandboxError(RuntimeError):
    pass


@dataclass
class ExecResult:
    command: str
    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool
    duration_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def clip(text: str, max_chars: int) -> str:
    """Keep head and tail of long output so errors at the end are not lost."""
    if len(text) <= max_chars:
        return text
    head = max_chars * 3 // 4
    tail = max_chars - head
    return text[:head] + f"\n...[{len(text) - max_chars} chars omitted]...\n" + text[-tail:]


class Sandbox:
    def __init__(
        self,
        workspace: Path | str,
        repro_api_key: str | None = None,
        timeout_s: float = 900,
        mem_mb: int = 8192,
        max_output_chars: int = 20000,
        bwrap_bin: str = "bwrap",
        repro_api_key_env: str | None = None,
    ) -> None:
        bwrap_path = shutil.which(bwrap_bin)
        if not bwrap_path:
            raise SandboxError(f"{bwrap_bin} not found on PATH")
        self.workspace = Path(workspace).resolve()
        if not self.workspace.is_dir():
            raise SandboxError(f"workspace missing: {self.workspace}")
        if repro_api_key and not repro_api_key_env:
            raise SandboxError("repro_api_key_env (name inside the sandbox) is required with a key")
        self._repro_key = repro_api_key
        self.repro_api_key_env = repro_api_key_env
        self.timeout_s = timeout_s
        self.mem_mb = mem_mb
        self.max_output_chars = max_output_chars
        self.bwrap_bin = bwrap_path

    def set_repro_api_key(self, api_key: str) -> None:
        """Activate reproduced-model credentials only after target selection."""
        if not api_key:
            raise SandboxError("reproduced-model API key is empty")
        if not self.repro_api_key_env:
            raise SandboxError("repro_api_key_env (name inside the sandbox) is not configured")
        self._repro_key = api_key

    def env(self) -> dict[str, str]:
        """The complete environment of bwrap and everything inside it."""
        env = {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "HOME": "/tmp",
            "TMPDIR": "/tmp",
            "LANG": "C.UTF-8",
        }
        if self._repro_key:
            env[self.repro_api_key_env] = self._repro_key
        return env

    def argv(self, command: str) -> list[str]:
        # bwrap is PID 1 in the sandbox, so its own environ and cmdline are readable via
        # /proc/1; it therefore gets only env() and no secrets on the command line.
        a = [
            self.bwrap_bin,
            "--die-with-parent",
            "--unshare-pid", "--unshare-ipc", "--unshare-uts",
            "--proc", "/proc",
            "--dev", "/dev",
        ]
        for d in SYSTEM_DIRS:
            if not os.path.exists(d):
                continue
            if os.path.islink(d):
                # Ubuntu usr-merge: /bin -> usr/bin etc. Recreate the link, do not bind it.
                a += ["--symlink", os.readlink(d), d]
            else:
                a += ["--ro-bind", d, d]
        a += [
            "--tmpfs", "/tmp",
            "--bind", str(self.workspace), WS_IN_SANDBOX,
            "--chdir", WS_IN_SANDBOX,
        ]
        a += ["/bin/bash", "-c", command]
        return a

    def _limits(self) -> None:
        limit = self.mem_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))

    def run(self, command: str, timeout_s: float | None = None) -> ExecResult:
        timeout = timeout_s or self.timeout_s
        t0 = time.monotonic()
        proc = subprocess.Popen(
            self.argv(command),
            env=self.env(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,   # own process group, so the whole tree can be killed
            preexec_fn=self._limits,
        )
        timed_out = False
        try:
            out, err = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(proc.pid, signal.SIGKILL)
            out, err = proc.communicate()
        return ExecResult(
            command=command,
            exit_code=None if timed_out else proc.returncode,
            stdout=out.decode("utf-8", "replace"),   # full output; tools.py clips for the model
            stderr=err.decode("utf-8", "replace"),
            timed_out=timed_out,
            duration_s=round(time.monotonic() - t0, 3),
        )


# ---------------------------------------------------------------- workspace
def _git(repo: Path, *args: str) -> str:
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True)
    return r.stdout.strip()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_workspace(
    target: dict[str, Any],
    candidates_root: Path | str,
    work_root: Path | str,
    run_id: str,
    paper_text: bool = True,
) -> dict[str, Any]:
    """Create <work_root>/<run_id>/{repo,paper}. Returns a manifest dict (not written into the workspace)."""
    base = Path(candidates_root) / target["candidate_dir"]
    repo_src = base / target["repo_dir"]
    expected = target["commit"]

    head = _git(repo_src, "rev-parse", "HEAD")
    if not head.startswith(expected):
        raise SandboxError(f"source HEAD {head[:7]} != expected {expected}")

    ws = Path(work_root).expanduser() / run_id
    if ws.exists():
        raise SandboxError(f"workspace already exists: {ws}")
    (ws / "repo").mkdir(parents=True)
    (ws / "paper").mkdir()

    # Committed bytes only: no .git, no working-tree edits, no untracked files.
    archive = subprocess.run(
        ["git", "-C", str(repo_src), "archive", "--format=tar", head],
        capture_output=True, check=True,
    ).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tf:
        tf.extractall(ws / "repo", filter="data")
    if (ws / "repo" / ".git").exists() or (ws / "repo" / "probe").exists():
        raise SandboxError("workspace contains .git or probe/; aborting")

    pdfs = sorted((base / target["paper_dir"]).glob("*.pdf"))
    if len(pdfs) != 1:
        raise SandboxError(f"expected exactly one paper PDF, found {len(pdfs)}")
    pdf = pdfs[0]
    shutil.copy2(pdf, ws / "paper" / pdf.name)
    if paper_text:
        subprocess.run(
            ["pdftotext", "-layout", str(ws / "paper" / pdf.name), str(ws / "paper" / "paper.txt")],
            check=True,
        )

    return {
        "run_id": run_id,
        "workspace": str(ws),
        "commit": head,
        "tree": _git(repo_src, "rev-parse", f"{head}^{{tree}}"),
        "repo_files": sum(1 for p in (ws / "repo").rglob("*") if p.is_file()),
        "paper_pdf": pdf.name,
        "paper_sha256": sha256_file(pdf),
        "paper_text_extracted": paper_text,
        "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "method": "git archive of commit; no .git, no working-tree edits, no probe/",
    }
