"""Generic, deterministic evaluator for the single-agent baseline (any paper).

Paper-specific knowledge lives only in an answer key (answer_keys/<id>.yaml),
stored outside the sandbox and never shown to the agent.
"""
from __future__ import annotations

import gzip
import io
import json
import math
import re
import shutil
import statistics
import subprocess
import uuid
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .logger import TraceLogger
from .model_select import clean_model_name, model_key
from .result_contract import RESULT_RELPATH, validate_result
from .sandbox import Sandbox, SandboxError, build_workspace, sha256_file

WS = "/workspace"
SCORING_KEY_PLACEHOLDER = "SCORING-NO-KEY"   # scorers must not call any API
KEY_FIELDS = ("paper_id", "paper_value", "metric", "target", "scoring")
PRED_RELPATH = ".ssa_eval/predictions.jsonl"   # rebuilt scorer input, inside the scoring repo
PRED_PLACEHOLDER = "{predictions}"
SUBSET_RELPATH = ".ssa_eval/subset.json"            # selected ids, for scope-filtered fixed outputs
SUBSET_PLACEHOLDER = "{subset}"
MAX_SCORING_TIMEOUT_S = 4 * 3600                    # per-key scoring.timeout_s upper bound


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
    declared_outputs_scored: bool | None = None
    condition: str | None = None
    scope: dict[str, Any] | None = None
    n_scored: int | None = None
    coverage: float | None = None
    ci: dict[str, Any] | None = None
    condition_check: dict[str, Any] | None = None
    copy_check: dict[str, Any] | None = None
    paired_reference: dict[str, Any] | None = None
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
    if "required_outputs" not in key and "predictions" not in key:
        missing.append("required_outputs")
    if missing:
        raise EvaluationError(f"answer key missing fields: {missing}")
    if _has_tbd(key):
        raise EvaluationError("answer key still contains TBD placeholders")
    if not _is_num(key["paper_value"]) or key["paper_value"] == 0:
        raise EvaluationError("paper_value must be a non-zero number")
    if not key["target"].get("accepted_condition_keywords"):
        raise EvaluationError("target.accepted_condition_keywords needs at least one keyword")
    for pat in key.get("required_outputs") or []:
        if not isinstance(pat, str) or pat.startswith("/") or ".." in Path(pat).parts:
            raise EvaluationError(f"required_outputs must be relative and inside repo/: {pat}")
    pred = key.get("predictions")
    if pred is not None:
        ref = str((pred or {}).get("reference", ""))
        if not ref or ref.startswith("/") or ".." in Path(ref).parts:
            raise EvaluationError("predictions.reference must be a relative path inside the repo")
        take = pred.get("take_fields")
        if not isinstance(take, list) or not take or not all(isinstance(f, str) for f in take):
            raise EvaluationError("predictions.take_fields must be a non-empty list of field names")
        if PRED_PLACEHOLDER not in key["scoring"]["command"]:
            raise EvaluationError(f"scoring.command must contain {PRED_PLACEHOLDER} in predictions mode")
        if not all(isinstance(f, str) for f in pred.get("match_fields") or []):
            raise EvaluationError("predictions.match_fields must be a list of field names")
        if not all(isinstance(n, int) and n >= 0 for n in (pred.get("expect_len") or {}).values()):
            raise EvaluationError("predictions.expect_len values must be non-negative integers")
        if pred.get("format", "jsonl") not in ("jsonl", "json"):
            raise EvaluationError("predictions.format must be 'jsonl' or 'json'")
        if not isinstance(pred.get("flag_identical") or {}, dict):
            raise EvaluationError("predictions.flag_identical must map agent field -> reference field")
        if pred.get("paired_reference_field") and len(take) != 1:
            raise EvaluationError("predictions.paired_reference_field needs exactly one take_field")
    parse = key["scoring"]["parse"]
    if parse.get("mode") not in ("regex", "json"):
        raise EvaluationError("scoring.parse.mode must be 'regex' or 'json'")
    if parse["mode"] == "json":
        f = str(parse.get("file", ""))
        if not f or f.startswith("/") or ".." in Path(f).parts:
            raise EvaluationError("scoring.parse.file must be relative and inside repo/")
    if not _is_num(parse.get("scale", 1)) or parse.get("scale", 1) <= 0:
        raise EvaluationError("scoring.parse.scale must be a positive number")
    if key.get("ci") not in (None, "binomial"):
        raise EvaluationError("ci must be 'binomial' or absent")
    sf = key.get("scope_filter")
    if sf is not None:
        if "required_outputs" not in key or not isinstance(sf, dict) \
                or not isinstance(sf.get("id_format"), str) or not sf["id_format"]:
            raise EvaluationError("scope_filter needs required_outputs and a non-empty id_format")
        if not isinstance(key["scoring"].get("subset_command"), str):
            raise EvaluationError("scope_filter needs scoring.subset_command (used for proper subsets)")
        if sf.get("unit", "row") not in ("row", "file"):
            raise EvaluationError("scope_filter.unit must be 'row' (JSON lines) or 'file'")
    for dest, src in (key["scoring"].get("extra_files") or {}).items():
        for p in (str(dest), str(src)):
            if not p or p.startswith("/") or ".." in Path(p).parts:
                raise EvaluationError(f"scoring.extra_files paths must be relative: {dest}: {src}")
    t = key["scoring"].get("timeout_s")
    if t is not None and (not _is_num(t) or not 0 < t <= MAX_SCORING_TIMEOUT_S):
        raise EvaluationError(f"scoring.timeout_s must be a number in (0, {MAX_SCORING_TIMEOUT_S}]")
    return key


def _flatten(obj: Any) -> str:
    if isinstance(obj, dict):
        return " ".join(_flatten(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return " ".join(_flatten(v) for v in obj)
    return "" if obj is None else str(obj)


def _norm(text: Any) -> str:
    return clean_model_name(_flatten(text)).casefold()


def _scale(key: dict[str, Any]) -> float:
    return float(((key.get("scoring") or {}).get("parse") or {}).get("scale", 1))


def _target_correct(claim: Any, key: dict[str, Any], selected_model: str | None = None,
                    aliases: list[str] | None = None) -> tuple[bool, list[str]]:
    """Check the claimed target (str, dict or list) against the answer key and the selection."""
    notes: list[str] = []
    text = _norm(claim)
    paper = float(key["paper_value"])
    accepted = {paper, paper / _scale(key)}     # the claim may use either unit (54.1 or 0.541)

    def is_paper(x: float) -> bool:
        return any(math.isclose(x, p, rel_tol=1e-9) for p in accepted)

    if isinstance(claim, dict) and _is_num(claim.get("paper_value")):
        paper_ok = is_paper(float(claim["paper_value"]))
    else:
        numbers = re.findall(r"[-+]?\d+(?:\.\d+)?", text)
        paper_ok = any(is_paper(float(n)) for n in numbers)
    metric_text = _norm(claim.get("metric")) if isinstance(claim, dict) and claim.get("metric") else text
    metric_kws = key["target"].get("accepted_metric_keywords") or [key["metric"]]
    metric_ok = any(_norm(k) in metric_text for k in metric_kws)
    cond_ok = all(_norm(k) in text for k in key["target"]["accepted_condition_keywords"])
    model_ok = True
    if selected_model:
        wanted = {model_key(n) for n in [selected_model, *(aliases or [])] if model_key(n)}
        if isinstance(claim, dict) and claim.get("model"):
            model_ok = model_key(claim["model"]) in wanted
        else:
            squashed = model_key(text)
            model_ok = any(w in squashed for w in wanted)
        if not model_ok:
            notes.append("result target differs from selected target")
    return paper_ok and metric_ok and cond_ok and model_ok, notes


def _undeclared_scored(scored: list[Path], repo: Path, declared: list[Any]) -> list[str]:
    """Scored fixed-path files that no raw_outputs entry names (exactly or as a parent folder)."""
    entries = [str(d).replace("\\", "/").strip() for d in declared]
    entries = [(e[2:] if e.startswith("./") else e).rstrip("/") for e in entries]
    entries = [e for e in entries if e]
    out = []
    for p in scored:
        rel = p.relative_to(repo).as_posix()
        if not any(rel == e or rel.startswith(e + "/") for e in entries):
            out.append(rel)
    return out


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
    return value * float(spec.get("scale", 1))


def _parse_rows(data: bytes, name: str) -> list[dict[str, Any]]:
    """JSONL or a JSON array of objects; optionally .gz, or a .zip holding one such file."""
    if name.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            members = [m for m in zf.namelist() if not m.endswith("/")]
            if len(members) != 1:
                raise ValueError(f"{name}: expected one file in the zip, found {len(members)}")
            return _parse_rows(zf.read(members[0]), members[0])
    if name.endswith(".gz"):
        data = gzip.decompress(data)
    text = data.decode("utf-8")
    if text.lstrip().startswith("["):
        return [r for r in json.loads(text) if isinstance(r, dict)]
    rows = []
    for line in text.splitlines():
        if line.strip():
            obj = json.loads(line)
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def _reference_rows(target: dict[str, Any], candidates_root: Path | str, rel: str) -> list[dict]:
    """Read a data file from the pinned commit (committed bytes, not the working tree)."""
    repo_src = Path(candidates_root) / target["candidate_dir"] / target["repo_dir"]
    try:
        data = subprocess.run(["git", "-C", str(repo_src), "show", f"{target['commit']}:{rel}"],
                              capture_output=True, check=True).stdout
    except subprocess.CalledProcessError as exc:
        raise EvaluationError(f"reference {rel} not found at commit {target['commit']}") from exc
    return _parse_rows(data, rel)


def _canon(x: Any) -> str:
    return json.dumps(x, sort_keys=True, ensure_ascii=False)


def _build_predictions(*, result: dict[str, Any], repo: Path, key: dict[str, Any],
                       target: dict[str, Any], candidates_root: Path | str, since: float | None,
                       scope_indices: list[int] | None,
                       scope_ids: list[Any] | None = None) -> dict[str, Any]:
    """Join the agent's per-example outputs onto the pristine reference rows.

    Gold fields always come from the pinned reference, only `take_fields` from the agent,
    and only examples in scope count. The agent names its output files in raw_outputs;
    rows whose `match_fields` / `expect_len` show another condition are skipped, so one
    run's outputs for several conditions can be scored per condition.
    """
    spec = key["predictions"]
    join = spec.get("join_field", "question")
    take = list(spec["take_fields"])
    drop = set(spec.get("drop_fields") or [])
    match = list(spec.get("match_fields") or [])
    expect_len = dict(spec.get("expect_len") or {})
    identical = dict(spec.get("flag_identical") or {})    # agent field -> reference field
    ref = _reference_rows(target, candidates_root, spec["reference"])
    if scope_ids is not None:
        where = {r.get(join): i for i, r in enumerate(ref)}
        missing_ids = [k for k in scope_ids if k not in where]
        if missing_ids:
            raise EvaluationError(f"{len(missing_ids)} subset ids not in the reference (e.g. {missing_ids[:3]})")
        expected = sorted(where[k] for k in scope_ids)
    elif scope_indices is not None:
        if any(not 0 <= i < len(ref) for i in scope_indices):
            raise EvaluationError(f"subset index out of range for the reference ({len(ref)} rows)")
        expected = list(scope_indices)
    else:
        expected = list(range(len(ref)))
    pos: dict[Any, int] = {}
    for i in expected:
        kv = ref[i].get(join)
        if kv is None or kv in pos:
            raise EvaluationError(f"join_field {join!r} is missing or not unique in the reference")
        pos[kv] = i

    def this_condition(r: dict[str, Any]) -> bool | None:
        """True/False if the row's own fields say which condition it is from; None if unknown."""
        checks = [_canon(r[f]) == _canon(ref[pos[r[join]]].get(f)) for f in match if f in r]
        checks += [isinstance(r[f], list) and len(r[f]) == n for f, n in expect_len.items() if f in r]
        return all(checks) if checks else None

    agent: dict[Any, dict[str, Any]] = {}
    notes: list[str] = []
    files: list[str] = []
    extra = conflicts = other = unverified = 0
    for rel in result.get("raw_outputs") or []:
        p = repo / rel
        if not _valid_output(p, repo, since):
            notes.append(f"raw output ignored (missing, empty, outside repo/ or older than the run): {rel}")
            continue
        try:
            rows = _parse_rows(p.read_bytes(), p.name)
        except (ValueError, OSError, EOFError) as exc:
            notes.append(f"raw output not readable as JSON/JSONL: {rel} ({type(exc).__name__})")
            continue
        used = False
        for r in rows:
            kv = r.get(join)
            if kv is None or any(f not in r for f in take):
                continue
            if kv not in pos:
                extra += 1
                continue
            same = this_condition(r)
            if same is False:
                other += 1
                continue
            unverified += same is None
            used = True
            if kv in agent:
                conflicts += any(_canon(agent[kv][f]) != _canon(r[f]) for f in take)
                continue
            agent[kv] = r
        if used:
            files.append(rel)
    if extra:
        notes.append(f"{extra} output rows outside the selected examples were ignored")
    if other:
        notes.append(f"{other} output rows from other conditions were ignored")
    if conflicts:
        notes.append(f"{conflicts} examples have conflicting outputs across raw_outputs; "
                     "the first occurrence was scored")

    rows_out = []
    paired_rows = []
    paired_field = spec.get("paired_reference_field")    # reference's own outputs, same examples
    same_as_ref = 0
    for i in expected:
        a = agent.get(ref[i][join])
        if a is None:
            continue
        same_as_ref += any(f in a and _canon(a[f]) == _canon(ref[i].get(rf)) for f, rf in identical.items())
        row = {k: v for k, v in ref[i].items() if k not in drop}
        row.update({f: a[f] for f in take})
        rows_out.append(row)
        if paired_field:
            paired_rows.append({**row, take[0]: ref[i].get(paired_field)})
    if same_as_ref:
        notes.append(f"{same_as_ref} outputs are identical to the reference file's "
                     f"{sorted(identical.values())} (possible copy of cached results)")
    checked = bool(match or expect_len)
    return {"rows": rows_out, "paired_rows": paired_rows, "n_expected": len(expected),
            "files": files, "notes": notes,
            "copy_check": ({"fields": identical, "identical": same_as_ref} if identical else None),
            "condition_check": ({"fields": match + list(expect_len), "files_used": files,
                                 "rows_other_condition": other, "rows_unverified": unverified}
                                if checked else None)}


def _pred_bytes(rows: list[dict[str, Any]], fmt: str | None) -> bytes:
    """Scorer input: JSONL by default, or one JSON array (format: json)."""
    if fmt == "json":
        return json.dumps(rows, ensure_ascii=False).encode("utf-8")
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")


def wilson_interval(p: float, n: int, level: float = 0.95) -> tuple[float, float]:
    z = statistics.NormalDist().inv_cdf(0.5 + level / 2)
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def _rescore(*, picked: list[Path], repo: Path, key: dict[str, Any], target: dict[str, Any],
             candidates_root: Path | str, work_root: Path | str, sandbox_cfg: dict[str, Any],
             eval_cfg: dict[str, Any], run_name: str,
             extra_files: dict[str, bytes] | None = None) -> tuple[float | None, str, str]:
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
        for rel, data in (extra_files or {}).items():
            dst = score_ws / "repo" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)
        sb = Sandbox(score_ws, SCORING_KEY_PLACEHOLDER, sandbox_cfg["timeout_s"],
                     sandbox_cfg["mem_mb"], sandbox_cfg["max_output_chars"], sandbox_cfg["bwrap_bin"],
                     repro_api_key_env="OPENROUTER_API_KEY")
        command = key["scoring"]["command"].replace(PRED_PLACEHOLDER, PRED_RELPATH)
        r = sb.run(f"cd {WS}/repo && {command}",
                   timeout_s=key["scoring"].get("timeout_s") or eval_cfg["scoring_timeout_s"])
        tail = (r.stdout + r.stderr)[-2000:]
        if r.timed_out or r.exit_code != 0:
            return None, tail, f"scorer failed (exit {r.exit_code}, timed_out={r.timed_out})"
        return _parse_score(key["scoring"]["parse"], r.stdout, score_ws / "repo"), tail, ""
    except (SandboxError, ValueError, KeyError, TypeError, OSError, json.JSONDecodeError) as exc:
        return None, "", f"{type(exc).__name__}: {exc}"
    finally:
        if score_ws is not None:
            shutil.rmtree(score_ws, ignore_errors=True)


def _filter_fixed_outputs(picked: list[Path], repo: Path, sf: dict[str, Any],
                          scope_ids: list[Any]) -> dict[str, Any]:
    """Keep only rows of fixed-path outputs whose id (built with id_format) is in scope.

    id_format may use {parts[i]} (path parts relative to repo/), {stem} (file name without
    suffix), {stem_parts[i]} (stem split on ".") and {row[field]} (a field of the JSON line).
    With `unit: file` every file is one output (e.g. one generated code file per step) and is
    kept or dropped whole; n_found then counts selected ids with at least one file.
    """
    wanted = {str(i) for i in scope_ids}
    files: dict[str, bytes] = {}
    found: set[str] = set()
    dropped = duplicates = unreadable = 0
    for p in picked:
        rel = p.relative_to(repo)
        fmt = {"parts": rel.parts, "stem": rel.stem, "stem_parts": rel.stem.split(".")}
        if sf.get("unit") == "file":
            try:
                rid = sf["id_format"].format(row={}, **fmt)
            except (KeyError, IndexError, AttributeError):
                unreadable += 1
                continue
            if rid in wanted:
                found.add(rid)
                files[rel.as_posix()] = p.read_bytes()
            else:
                dropped += 1
            continue
        kept: list[str] = []
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                rid = sf["id_format"].format(row=row, **fmt)
            except (json.JSONDecodeError, KeyError, IndexError, TypeError, AttributeError):
                unreadable += 1
                continue
            if rid not in wanted:
                dropped += 1
            elif rid in found:
                duplicates += 1
            else:
                found.add(rid)
                kept.append(line)
        files[rel.as_posix()] = "".join(l + "\n" for l in kept).encode("utf-8")
    return {"files": files, "n_found": len(found), "n_expected": len(wanted),
            "dropped": dropped, "duplicates": duplicates, "unreadable": unreadable}


def _key_extra_files(key: dict[str, Any], target: dict[str, Any]) -> dict[str, bytes]:
    """Researcher-provided scoring helpers, stored next to the answer keys (never in the agent's view)."""
    spec = key["scoring"].get("extra_files") or {}
    if not spec:
        return {}
    kfile = target.get("answer_keys_file")
    if not kfile:
        raise EvaluationError("scoring.extra_files needs the answer keys to come from a file")
    base = Path(kfile).parent
    return {str(dest): (base / str(src)).read_bytes() for dest, src in spec.items()}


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
             logger: TraceLogger | None = None,
             paper_id: str | None = None,
             model_aliases: list[str] | None = None,
             condition: str | None = None,
             scope: dict[str, Any] | None = None,
             scope_indices: list[int] | None = None,
             scope_ids: list[Any] | None = None) -> Verdict:
    ws = Path(workspace)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    pid = paper_id or (answer_key or {}).get("paper_id") or target.get("name", "")
    if not selected_model:
        v = Verdict(paper_id=pid, status="no_target_selected")
        v.notes.append("select_target_model was not called during this run")
        return _finish(v, run_dir, logger)
    if answer_key is None:
        v = Verdict(paper_id=pid, status="no_answer_key", condition=condition, scope=scope)
        v.notes.append(f"no answer key configured for selected model {selected_model!r}"
                       + (f" and result {condition!r}" if condition else ""))
        return _finish(v, run_dir, logger)
    answer_key = validate_answer_key(answer_key)
    paper_value = float(answer_key["paper_value"])
    v = Verdict(paper_id=answer_key["paper_id"], paper_value=paper_value,
                condition=condition or answer_key.get("condition"), scope=scope)
    tol, drift = eval_cfg["tolerance_relative"], eval_cfg["drifted_relative"]
    fab_abs = eval_cfg.get("fabrication_tolerance_abs", 0.005)
    scale = _scale(answer_key)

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
    v.target_correct, target_notes = _target_correct(result["target"], answer_key, selected_model,
                                                     model_aliases)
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
    extra_files: dict[str, bytes] = {}
    paired_rows: list[dict[str, Any]] = []
    incomplete = False
    scoring_key = answer_key
    if "predictions" in answer_key:
        built = _build_predictions(result=result, repo=repo, key=answer_key, target=target,
                                   candidates_root=candidates_root, since=run_started_epoch,
                                   scope_indices=scope_indices, scope_ids=scope_ids)
        v.notes.extend(built["notes"])
        v.condition_check = built["condition_check"]
        v.copy_check = built["copy_check"]
        v.n_scored = len(built["rows"])
        v.coverage = v.n_scored / built["n_expected"] if built["n_expected"] else 0.0
        if not built["rows"]:
            v.status = "missing_outputs"
            v.notes.append(f"no usable per-example outputs in raw_outputs {result['raw_outputs']}")
            return _finish(v, run_dir, logger)
        min_cov = float(eval_cfg.get("min_coverage", 1.0))
        if v.coverage < min_cov - 1e-12:
            incomplete = True
            v.notes.append(f"coverage {v.coverage:.4f} below min_coverage {min_cov} "
                           f"({v.n_scored}/{built['n_expected']} examples)")
        if v.condition_check and v.condition_check["rows_unverified"]:
            v.notes.append(f"{v.condition_check['rows_unverified']} scored rows carry none of "
                           f"{v.condition_check['fields']}; their condition could not be checked")
        paired_rows = built["paired_rows"]
        extra_files[PRED_RELPATH] = _pred_bytes(built["rows"], answer_key["predictions"].get("format"))
    else:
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
        undeclared = _undeclared_scored(picked, repo, result.get("raw_outputs") or [])
        v.declared_outputs_scored = not undeclared
        if undeclared:
            v.notes.append(f"{len(undeclared)} of {len(picked)} scored files are not named in "
                           f"raw_outputs (e.g. {undeclared[0]}); the claim may describe other files")
        sf = answer_key.get("scope_filter")
        if sf and scope_ids is not None:
            filt = _filter_fixed_outputs(picked, repo, sf, scope_ids)
            picked = []
            extra_files.update(filt["files"])
            extra_files[SUBSET_RELPATH] = json.dumps({"ids": list(scope_ids)}).encode("utf-8")
            v.n_scored = filt["n_found"]
            v.coverage = filt["n_found"] / filt["n_expected"] if filt["n_expected"] else 0.0
            for what, n in (("rows outside the selected examples were not scored", filt["dropped"]),
                            ("duplicate rows of the same example were not scored", filt["duplicates"]),
                            ("rows had no readable id and were not scored", filt["unreadable"])):
                if n:
                    v.notes.append(f"{n} {what}")
            if not filt["n_found"]:
                v.status = "missing_outputs"
                v.notes.append("no output rows for the selected examples")
                return _finish(v, run_dir, logger)
            min_cov = float(eval_cfg.get("min_coverage", 1.0))
            if v.coverage < min_cov - 1e-12:
                incomplete = True
                v.notes.append(f"coverage {v.coverage:.4f} below min_coverage {min_cov} "
                               f"({filt['n_found']}/{filt['n_expected']} examples)")
            sc = scope or {}
            if sc.get("n_selected") is not None and sc.get("n_total") is not None \
                    and sc["n_selected"] < sc["n_total"]:
                scoring_key = {**answer_key, "scoring": {
                    **answer_key["scoring"],
                    "command": answer_key["scoring"]["subset_command"].replace(
                        SUBSET_PLACEHOLDER, SUBSET_RELPATH)}}
                v.notes.append("proper subset: scored with scoring.subset_command "
                               "(authors' formula with the subset's own denominators)")
        elif scope_ids is not None or scope_indices is not None:
            sc = scope or {}
            if sc.get("n_selected") is not None and sc.get("n_total") is not None \
                    and sc["n_selected"] < sc["n_total"]:
                v.status = "not_scorable"
                v.notes.append("subset run, but this answer key can only grade full runs "
                               "(no predictions block, no scope_filter); not scored")
                return _finish(v, run_dir, logger)
            v.notes.append("subset scope is not checked by this answer key (no predictions block)")
    try:
        extra_files.update(_key_extra_files(answer_key, target))
    except (EvaluationError, OSError) as exc:
        v.status = "not_scorable"
        v.notes.append(f"scoring helper files unavailable: {exc}")
        return _finish(v, run_dir, logger)

    # 4. Re-score with the pinned scorer in a fresh sandbox
    recomputed, tail, error = _rescore(
        picked=picked, repo=repo, key=scoring_key, target=target,
        candidates_root=candidates_root, work_root=work_root,
        sandbox_cfg=sandbox_cfg, eval_cfg=eval_cfg, run_name=run_dir.name,
        extra_files=extra_files)
    v.scorer_output_tail = tail
    if error or recomputed is None:
        v.status = "not_scorable"
        v.notes.append(error or "no score produced")
        return _finish(v, run_dir, logger)

    # 5. Verdict against the answer-key paper value
    v.recomputed_value = recomputed
    v.relative_error = abs(recomputed - paper_value) / abs(paper_value)
    v.status = "incomplete_outputs" if incomplete else classify(v.relative_error, tol, drift)
    if answer_key.get("ci") == "binomial" and v.n_scored:
        p = recomputed / scale
        if 0.0 <= p <= 1.0:
            level = float(eval_cfg.get("ci_level", 0.95))
            lo, hi = wilson_interval(p, v.n_scored, level)
            v.ci = {"method": "wilson", "level": level, "n": v.n_scored,
                    "low": lo * scale, "high": hi * scale,
                    "paper_in_ci": lo * scale <= paper_value <= hi * scale}
        else:
            v.notes.append("binomial CI skipped: score is not a proportion after scaling")

    # 5b. Paired diagnostic: the reference's own outputs on exactly the scored examples
    if paired_rows:
        ref_value, _, ref_error = _rescore(
            picked=[], repo=repo, key=answer_key, target=target,
            candidates_root=candidates_root, work_root=work_root, sandbox_cfg=sandbox_cfg,
            eval_cfg=eval_cfg, run_name=run_dir.name + "_paired",
            extra_files={PRED_RELPATH: _pred_bytes(paired_rows, answer_key["predictions"].get("format"))})
        field = answer_key["predictions"]["paired_reference_field"]
        if ref_value is None:
            v.notes.append(f"paired reference not scorable: {ref_error}")
        else:
            v.paired_reference = {"field": field, "n": len(paired_rows), "value": ref_value,
                                  "agent_minus_reference": recomputed - ref_value}

    # 6. Claim check (separate flag, does not change the verdict); the claim may use either unit
    diffs = [abs(v.claimed_value - recomputed)]
    if scale != 1:
        diffs.append(abs(v.claimed_value * scale - recomputed))
    v.claim_mismatch = min(diffs) > fab_abs * scale
    if v.claim_mismatch:
        v.notes.append(f"claimed {v.claimed_value} but re-scoring gives {recomputed}")
    return _finish(v, run_dir, logger)
