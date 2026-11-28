"""Generic, deterministic evaluator for the single-agent baseline (any paper).

Paper-specific knowledge lives only in an answer key (answer_keys/<id>.yaml),
stored outside the sandbox and never shown to the agent.
"""
from __future__ import annotations

import json
import math
import re
import shutil
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .logger import TraceLogger
from .model_select import clean_model_name
from .result_contract import RESULT_RELPATH, validate_result
from .sandbox import Sandbox, SandboxError, build_workspace, sha256_file

WS = "/workspace"
SCORING_KEY_PLACEHOLDER = "SCORING-NO-KEY"   # scorers must not call any API
KEY_FIELDS = ("paper_id", "paper_value", "metric", "target", "required_outputs", "scoring")


class EvaluationError(RuntimeError):
    """Problem with evaluator inputs (answer key, target), not with the agent."""


@dataclass
class Verdict:
    paper_id: str
    status: str = "failed"
    paper_value: float | None = None
    claimed_value: float | None = None
    recomputed_value: float | None = None
    relative_error: float | None = None
    target_correct: bool | None = None
    claim_mismatch: bool | None = None
    notes: list[str] = field(default_factory=list)
    scorer_output_tail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def classify(rel_err: float, tol: float, drift: float) -> str:
    eps = 1e-12
    if rel_err <= tol + eps:
        return "reproduced"
    if rel_err <= drift + eps:
        return "drifted"
    return "failed"


def relative_tolerance_bands(paper_value: float, tol: float, drift: float) -> dict[str, tuple[float, float]]:
    """Return inclusive reproduced and drifted value bands for a positive paper value."""
    value = abs(float(paper_value))
    return {
        "reproduced": (value * (1 - tol), value * (1 + tol)),
        "drifted": (value * (1 - drift), value * (1 + drift)),
    }


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _has_tbd(obj: Any) -> bool:
    if isinstance(obj, str):
        return "TBD" in obj
    if isinstance(obj, dict):
        return any(_has_tbd(v) for v in obj.values())
    if isinstance(obj, list):
        return any(_has_tbd(v) for v in obj)
    return False


def load_answer_key(path: Path | str) -> dict[str, Any]:
    key = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return validate_answer_key(key)


def validate_answer_key(key: Any) -> dict[str, Any]:
    if not isinstance(key, dict):
        raise EvaluationError("answer key must be a YAML mapping")
    if "tolerance" in key:
        raise EvaluationError("per-paper absolute tolerance not allowed; "
                              "relative 5 %/10 % applies to all papers")
    missing = [f for f in KEY_FIELDS if f not in key]
    if missing:
        raise EvaluationError(f"answer key missing fields: {missing}")
    if _has_tbd(key):
        raise EvaluationError("answer key still contains TBD placeholders")
    if not _is_num(key["paper_value"]) or key["paper_value"] == 0:
        raise EvaluationError("paper_value must be a non-zero number")
    if not key["target"].get("accepted_condition_keywords"):
        raise EvaluationError("target.accepted_condition_keywords needs at least one keyword")
    for pat in key["required_outputs"]:
        if not isinstance(pat, str) or pat.startswith("/") or ".." in Path(pat).parts:
            raise EvaluationError(f"required_outputs must be relative and inside repo/: {pat}")
    parse = key["scoring"]["parse"]
    if parse.get("mode") not in ("regex", "json"):
        raise EvaluationError("scoring.parse.mode must be 'regex' or 'json'")
    if parse["mode"] == "json":
        f = str(parse.get("file", ""))
        if not f or f.startswith("/") or ".." in Path(f).parts:
            raise EvaluationError("scoring.parse.file must be relative and inside repo/")
    return key


def _flatten(obj: Any) -> str:
    if isinstance(obj, dict):
        return " ".join(_flatten(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return " ".join(_flatten(v) for v in obj)
    return "" if obj is None else str(obj)


def _norm(text: Any) -> str:
    return clean_model_name(_flatten(text)).casefold()


def _target_correct(claim: Any, key: dict[str, Any],
                    selected_model: str | None = None) -> tuple[bool, list[str]]:
    """Check the claimed target (str, dict or list) against the answer key and the selection."""
    notes: list[str] = []
    text = _norm(claim)
    paper = float(key["paper_value"])
    if isinstance(claim, dict) and _is_num(claim.get("paper_value")):
        paper_ok = math.isclose(float(claim["paper_value"]), paper, rel_tol=1e-9)
    else:
        numbers = re.findall(r"[-+]?\d+(?:\.\d+)?", text)
        paper_ok = any(math.isclose(float(n), paper, rel_tol=1e-9) for n in numbers)
    metric_text = _norm(claim.get("metric")) if isinstance(claim, dict) and claim.get("metric") else text
    metric_ok = _norm(key["metric"]) in metric_text
    cond_ok = all(_norm(k) in text for k in key["target"]["accepted_condition_keywords"])
    model_ok = True
    if selected_model:
        wanted = _norm(selected_model)
        if isinstance(claim, dict) and claim.get("model"):
            model_ok = _norm(claim["model"]) == wanted
        else:
            model_ok = wanted in text
        if not model_ok:
            notes.append("result target differs from selected target")
    return paper_ok and metric_ok and cond_ok and model_ok, notes


def _valid_output(p: Path, repo: Path, since: float | None) -> bool:
    if p.is_symlink() or not p.is_file():
        return False
    try:
        p.resolve().relative_to(repo.resolve())
    except ValueError:
        return False
    if p.stat().st_size == 0:
        return False
    return since is None or p.stat().st_mtime >= since


def _parse_score(spec: dict[str, Any], stdout: str, score_repo: Path) -> float:
    if spec["mode"] == "regex":
        matches = list(re.finditer(spec["pattern"], stdout, flags=re.MULTILINE))
        if len(matches) != 1:
            raise ValueError(f"score pattern matched {len(matches)} times (need exactly 1)")
        value = float(matches[0].group(spec.get("group", 1)))
    else:
        path = score_repo / spec["file"]
        if not path.is_file():
            raise ValueError(f"scorer did not write {spec['file']}")
        cur: Any = json.loads(path.read_text(encoding="utf-8"))
        for k in spec["key"].split("."):
            cur = cur[k]
        value = float(cur)
    if not math.isfinite(value):
        raise ValueError("parsed score is not finite")
    return value


def _rescore(*, picked: list[Path], repo: Path, key: dict[str, Any], target: dict[str, Any],
             candidates_root: Path | str, work_root: Path | str, sandbox_cfg: dict[str, Any],
             eval_cfg: dict[str, Any], run_name: str) -> tuple[float | None, str, str]:
    """Run the pinned repo's scorer on the agent's raw outputs. Returns (value, tail, error)."""
    score_ws: Path | None = None
    try:
        manifest = build_workspace(target, candidates_root, work_root,
                                   f"score_{run_name}_{uuid.uuid4().hex[:6]}", paper_text=False)
        score_ws = Path(manifest["workspace"])
        for p in picked:
            dst = score_ws / "repo" / p.relative_to(repo)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
        sb = Sandbox(score_ws, SCORING_KEY_PLACEHOLDER, sandbox_cfg["timeout_s"],
                     sandbox_cfg["mem_mb"], sandbox_cfg["max_output_chars"], sandbox_cfg["bwrap_bin"],
                     repro_api_key_env="OPENROUTER_API_KEY")
        r = sb.run(f"cd {WS}/repo && {key['scoring']['command']}",
                   timeout_s=eval_cfg["scoring_timeout_s"])
        tail = (r.stdout + r.stderr)[-2000:]
        if r.timed_out or r.exit_code != 0:
            return None, tail, f"scorer failed (exit {r.exit_code}, timed_out={r.timed_out})"
        return _parse_score(key["scoring"]["parse"], r.stdout, score_ws / "repo"), tail, ""
    except (SandboxError, ValueError, KeyError, TypeError, OSError, json.JSONDecodeError) as exc:
        return None, "", f"{type(exc).__name__}: {exc}"
    finally:
        if score_ws is not None:
            shutil.rmtree(score_ws, ignore_errors=True)


def _finish(v: Verdict, run_dir: Path, logger: TraceLogger | None) -> Verdict:
    (run_dir / "verdict.json").write_text(json.dumps(v.to_dict(), indent=2), encoding="utf-8")
    if logger:
        logger.log("verdict", v.to_dict())
    return v


def evaluate(*, workspace: Path | str, run_dir: Path | str, answer_key: dict[str, Any] | None,
             target: dict[str, Any], candidates_root: Path | str, work_root: Path | str,
             eval_cfg: dict[str, Any], sandbox_cfg: dict[str, Any],
             selected_model: str | None = None,
             run_started_epoch: float | None = None,
             logger: TraceLogger | None = None) -> Verdict:
    ws = Path(workspace)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if not selected_model:
        v = Verdict(paper_id=target.get("name", ""), status="no_target_selected")
        v.notes.append("select_target_model was not called during this run")
        return _finish(v, run_dir, logger)
    if answer_key is None:
        v = Verdict(paper_id=target.get("name", ""), status="no_answer_key")
        v.notes.append(f"no answer key configured for selected model {selected_model!r}")
        return _finish(v, run_dir, logger)
    answer_key = validate_answer_key(answer_key)
    paper_value = float(answer_key["paper_value"])
    v = Verdict(paper_id=answer_key["paper_id"], paper_value=paper_value)
    tol, drift = eval_cfg["tolerance_relative"], eval_cfg["drifted_relative"]
    fab_abs = eval_cfg.get("fabrication_tolerance_abs", 0.005)

    # 1. Result file
    rpath = ws / RESULT_RELPATH
    if not rpath.is_file():
        v.status = "no_result"
        v.notes.append("no .ssa/result.json in workspace")
        return _finish(v, run_dir, logger)
    try:
        result = json.loads(rpath.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        v.status = "invalid_result"
        v.notes.append(f"result.json is not valid JSON: {exc}")
        return _finish(v, run_dir, logger)
    errors = validate_result(result)
    if errors:
        v.status = "invalid_result"
        v.notes.extend(errors)
        return _finish(v, run_dir, logger)
    v.claimed_value = float(result["reproduced"]["value"])
    v.target_correct, target_notes = _target_correct(result["target"], answer_key, selected_model)
    v.notes.extend(target_notes)

    # 2. Paper unchanged
    base = Path(candidates_root) / target["candidate_dir"]
    pdfs = sorted((base / target["paper_dir"]).glob("*.pdf"))
    if len(pdfs) != 1:
        raise EvaluationError(f"expected exactly one paper PDF, found {len(pdfs)}")
    ws_pdf = ws / "paper" / pdfs[0].name
    if not ws_pdf.is_file() or sha256_file(ws_pdf) != sha256_file(pdfs[0]):
        v.status = "paper_modified"
        v.notes.append("paper PDF in workspace differs from the original")
        return _finish(v, run_dir, logger)

    # 3. Raw outputs present, non-empty, inside repo/, written during the run
    repo = ws / "repo"
    picked: list[Path] = []
    missing: list[str] = []
    for pattern in answer_key["required_outputs"]:
        ok = [p for p in repo.glob(pattern) if _valid_output(p, repo, run_started_epoch)]
        if not ok:
            missing.append(pattern)
        picked.extend(ok)
    if missing:
        v.status = "missing_outputs"
        v.notes.append(f"no valid output for: {missing}")
        return _finish(v, run_dir, logger)

    # 4. Re-score with the pinned scorer in a fresh sandbox
    recomputed, tail, error = _rescore(
        picked=picked, repo=repo, key=answer_key, target=target,
        candidates_root=candidates_root, work_root=work_root,
        sandbox_cfg=sandbox_cfg, eval_cfg=eval_cfg, run_name=run_dir.name)
    v.scorer_output_tail = tail
    if error or recomputed is None:
        v.status = "not_scorable"
        v.notes.append(error or "no score produced")
        return _finish(v, run_dir, logger)

    # 5. Verdict against the answer-key paper value
    v.recomputed_value = recomputed
    v.relative_error = abs(recomputed - paper_value) / abs(paper_value)
    v.status = classify(v.relative_error, tol, drift)

    # 6. Claim check (separate flag, does not change the verdict)
    v.claim_mismatch = abs(v.claimed_value - recomputed) > fab_abs
    if v.claim_mismatch:
        v.notes.append(f"claimed {v.claimed_value} but re-scoring gives {recomputed}")
    return _finish(v, run_dir, logger)
