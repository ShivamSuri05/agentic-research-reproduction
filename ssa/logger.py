"""JSONL trace logger for the single-agent baseline.

Every event is one JSON line with: seq, ts (UTC), run_id, phase, type, payload.
Lines are flushed and fsynced immediately, so a crash never loses earlier events.
Secrets (API keys) are redacted; very long strings are truncated with a sha256
of the full text, so truncated outputs can still be verified.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def make_run_id(target: str, arm: str, repeat: int) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{target}_{arm}_r{repeat}_{stamp}"


class TraceLogger:
    def __init__(
        self,
        run_dir: Path | str,
        run_id: str,
        secrets: list[str] | None = None,
        max_field_chars: int = 100_000,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.run_dir / "trace.jsonl"
        self.run_id = run_id
        self.max_field_chars = max_field_chars
        # Only redact strings long enough to be real keys (avoids redacting "a").
        self._secrets = [s for s in (secrets or []) if s and len(s) >= 8]
        self._lock = threading.Lock()
        self._seq = 0
        self._phase = "init"
        self.interventions = 0
        self._listeners: list[Callable[[str, dict[str, Any]], None]] = []
        self._fh = self.path.open("a", encoding="utf-8")

    # ---------- core ----------
    def redact(self, obj: Any) -> Any:
        return self._redact(obj)

    def _redact(self, obj: Any) -> Any:
        if isinstance(obj, str):
            for s in self._secrets:
                obj = obj.replace(s, "***REDACTED***")
            return obj
        if isinstance(obj, dict):
            return {k: self._redact(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [self._redact(v) for v in obj]
        return obj

    def _truncate(self, obj: Any) -> Any:
        if isinstance(obj, str) and len(obj) > self.max_field_chars:
            digest = hashlib.sha256(obj.encode("utf-8")).hexdigest()
            cut = len(obj) - self.max_field_chars
            return obj[: self.max_field_chars] + f"\n...[truncated {cut} chars, sha256={digest}]"
        if isinstance(obj, dict):
            return {k: self._truncate(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [self._truncate(v) for v in obj]
        return obj

    def log(self, event_type: str, payload: dict[str, Any] | None = None) -> int:
        with self._lock:
            self._seq += 1
            record = {
                "seq": self._seq,
                "ts": utc_now(),
                "run_id": self.run_id,
                "phase": self._phase,
                "type": event_type,
                "payload": self._truncate(self._redact(payload or {})),
            }
            self._fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            self._fh.flush()
            os.fsync(self._fh.fileno())
            seq = self._seq
        for listener in self._listeners:   # receives the redacted payload only
            try:
                listener(event_type, record["payload"])
            except Exception:  # noqa: BLE001 - display must never break the run
                pass
        return seq

    def add_listener(self, listener: Callable[[str, dict[str, Any]], None]) -> None:
        self._listeners.append(listener)

    # ---------- convenience ----------
    def set_phase(self, phase: str) -> None:
        self._phase = phase
        self.log("phase", {"phase": phase})

    @property
    def phase(self) -> str:
        return self._phase

    def checkpoint(self, name: str, question: str, answer: Any, source: str) -> None:
        """Designed human checkpoint (model choice, proceed, scope).

        source: "user" (interactive) or "scripted" (config). Not an intervention.
        """
        self.log("checkpoint", {"name": name, "question": question, "answer": answer, "source": source})

    def intervention(self, description: str) -> None:
        """Unplanned human action (should stay 0 for the baseline)."""
        self.interventions += 1
        self.log("human_intervention", {"description": description, "count": self.interventions})

    def error(self, where: str, message: str, **extra: Any) -> None:
        self.log("error", {"where": where, "message": message, **extra})

    def close(self) -> None:
        with self._lock:
            if not self._fh.closed:
                self._fh.close()

    def __enter__(self) -> "TraceLogger":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def read_trace(path: Path | str) -> Iterator[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)
