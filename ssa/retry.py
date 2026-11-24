"""Small reusable helpers for bounded HTTP retry policies."""
from __future__ import annotations

import random
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Callable


def retryable_status(status: int | None) -> bool:
    return status in (408, 429) or (status is not None and 500 <= status <= 599)


def retry_after_seconds(raw: str | None, now: datetime | None = None) -> float | None:
    if raw is None:
        return None
    try:
        return max(0.0, float(raw.strip()))
    except (TypeError, ValueError):
        try:
            retry_at = parsedate_to_datetime(raw)
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=timezone.utc)
            current = now or datetime.now(timezone.utc)
            return max(0.0, (retry_at - current).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return None


def retry_delay(*, attempt: int, base_s: float, max_s: float,
                retry_after: str | None = None, honor_retry_after: bool = True,
                random_fn: Callable[[float, float], float] = random.uniform) -> float:
    exponential = min(max(0.0, base_s) * (2 ** max(0, attempt - 1)), max(0.0, max_s))
    computed = exponential + random_fn(0.0, exponential * 0.2)
    if honor_retry_after:
        server_delay = retry_after_seconds(retry_after)
        if server_delay is not None:
            computed = max(computed, server_delay)
    return min(computed, max(0.0, max_s) * 2)


def provider_from_error(body: Any) -> str | None:
    if not isinstance(body, dict):
        return None
    error = body.get("error")
    if not isinstance(error, dict):
        return None
    metadata = error.get("metadata")
    if isinstance(metadata, dict):
        value = metadata.get("provider_name") or metadata.get("provider")
        if value:
            return str(value)
    value = error.get("provider")
    return str(value) if value else None
