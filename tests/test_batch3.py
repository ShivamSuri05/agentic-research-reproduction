import shutil
import subprocess

import pytest

from ssa.sandbox import Sandbox, build_workspace, clip, SandboxError

REPRO = "REPRO-TEST-KEY-0123456789"


def _git(cwd, *args):
    return subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True, check=True).stdout.strip()


@pytest.fixture
def fake_candidate(tmp_path):
    repo = tmp_path / "cand" / "X" / "src"
    repo.mkdir(parents=True)
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@t")
    _git(repo, "config", "user.name", "t")
    (repo / "a.txt").write_text("committed\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "c1")
    commit = _git(repo, "rev-parse", "HEAD")
    # Uncommitted edits that must NOT reach the workspace
    (repo / "a.txt").write_text("EDITED\n")
    (repo / "b.txt").write_text("untracked\n")
    paper = tmp_path / "cand" / "X" / "paper"
    paper.mkdir()
    (paper / "p.pdf").write_bytes(b"%PDF-1.4 dummy")
    target = {"candidate_dir": "X", "paper_dir": "paper", "repo_dir": "src", "commit": commit}
    return tmp_path / "cand", target


def test_workspace_has_committed_bytes_only(tmp_path, fake_candidate):
    cand_root, target = fake_candidate
    m = build_workspace(target, cand_root, tmp_path / "work", "run1", paper_text=False)
    ws = tmp_path / "work" / "run1"
    assert (ws / "repo" / "a.txt").read_text() == "committed\n"
    assert not (ws / "repo" / "b.txt").exists()
    assert not (ws / "repo" / ".git").exists()
    assert (ws / "paper" / "p.pdf").exists()
    assert m["commit"] == target["commit"] and len(m["paper_sha256"]) == 64


def test_workspace_refuses_wrong_commit(tmp_path, fake_candidate):
    cand_root, target = fake_candidate
    with pytest.raises(SandboxError):
        build_workspace({**target, "commit": "deadbeef"}, cand_root, tmp_path / "w", "run2", False)


def test_workspace_refuses_overwrite(tmp_path, fake_candidate):
    cand_root, target = fake_candidate
    build_workspace(target, cand_root, tmp_path / "w", "run3", False)
    with pytest.raises(SandboxError):
        build_workspace(target, cand_root, tmp_path / "w", "run3", False)


def test_argv_hides_host_paths_and_network(tmp_path):
    if not shutil.which("bwrap"):
        pytest.skip("bwrap not installed")
    sb = Sandbox(tmp_path, REPRO, repro_api_key_env="OPENROUTER_API_KEY")
    argv = sb.argv("echo hi")
    joined = " ".join(argv)
    assert "/mnt/d" not in joined
    assert "/home" not in joined
    assert "--unshare-net" not in argv
    assert REPRO not in joined and "--setenv" not in argv
    assert sb.env()["OPENROUTER_API_KEY"] == REPRO


def test_clip_keeps_head_and_tail():
    s = "A" * 100 + "B" * 100
    out = clip(s, 50)
    assert out.startswith("A") and out.endswith("B")
    assert "omitted" in out
    assert clip("short", 50) == "short"
