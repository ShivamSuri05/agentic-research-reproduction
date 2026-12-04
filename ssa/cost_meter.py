"""Cost accounting: agent LLM vs reproduced model, kept strictly separate.

Two independent sources:
  1. Per-call `usage` returned by OpenRouter for each agent LLM response.
  2. Key-level spend (GET /key) for both keys, snapshotted at phase boundaries.
The reproduced-model cost is ONLY taken from the repro-key delta (source 2),
so it never depends on what the agent reports.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass
import random
from typing import Any, Callable

import httpx

from .logger import TraceLogger, utc_now
from .retry import provider_from_error, retry_delay, retryable_status


# ---------------------------------------------------------------- per-call usage
@dataclass
class LLMCallCost:
    phase: str
    model: str | None
    provider: str | None
    generation_id: str | None
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    cached_tokens: int
    cost_usd: float | None


def parse_usage(resp: dict[str, Any], phase: str) -> LLMCallCost:
    u = resp.get("usage") or {}
    ctd = u.get("completion_tokens_details") or {}
    ptd = u.get("prompt_tokens_details") or {}
    cost = u.get("cost")
    return LLMCallCost(
        phase=phase,
        model=resp.get("model"),
        provider=resp.get("provider"),
        generation_id=resp.get("id"),
        prompt_tokens=int(u.get("prompt_tokens") or 0),
        completion_tokens=int(u.get("completion_tokens") or 0),
        reasoning_tokens=int(ctd.get("reasoning_tokens") or 0),
        cached_tokens=int(ptd.get("cached_tokens") or 0),
        cost_usd=float(cost) if cost is not None else None,
    )


# ---------------------------------------------------------------- key usage
class KeyUsageClient:
    """Reads total spend of one OpenRouter key. Free call, no tokens used."""

    def __init__(self, api_key: str, base_url: str = "https://openrouter.ai/api/v1",
                 client: httpx.Client | None = None, timeout: float = 20.0,
                 logger: TraceLogger | None = None,
                 retry_cfg: dict[str, Any] | None = None,
                 sleep: Callable[[float], None] = time.sleep,
                 random_fn: Callable[[float, float], float] = random.uniform) -> None:
        if not api_key:
            raise ValueError("empty API key")
        self._key = api_key
        self.base_url = base_url.rstrip("/")
        self._client = client or httpx.Client(timeout=timeout)
        retry = retry_cfg or {"max_attempts": 3, "base_s": 1, "max_s": 5,
                      "honor_retry_after": True}
        self.max_attempts = max(1, int(retry.get("max_attempts", 3)))
        self.retry_base_s = float(retry.get("base_s", 1))
        self.retry_max_s = float(retry.get("max_s", 5))
        self.honor_retry_after = bool(retry.get("honor_retry_after", True))
        self.logger = logger
        self._sleep = sleep
        self._random = random_fn
        self.retry_wait_s = 0.0
        self._request_n = 0

    def usage(self) -> dict[str, Any]:
        headers = {"Authorization": f"Bearer {self._key}"}
        last_error: Exception | None = None
        for path in ("/key", "/auth/key"):  # current endpoint, then legacy
            self._request_n += 1
            n = self._request_n
            endpoint_missing = False
            for attempt in range(1, self.max_attempts + 1):
                retry_after = None
                provider = None
                status = None
                try:
                    r = self._client.get(self.base_url + path, headers=headers)
                except httpx.TransportError as exc:
                    reason = f"{type(exc).__name__}: {exc}"
                    status = None
                    body = None
                    retryable = True
                else:
                    status = r.status_code
                    retry_after = r.headers.get("Retry-After")
                    try:
                        body = r.json()
                    except ValueError:
                        body = None
                    if status == 404:
                        endpoint_missing = True
                        break
                    if status >= 400:
                        err = body.get("error") if isinstance(body, dict) else None
                        reason = str(err.get("message") if isinstance(err, dict) else r.text[:300])
                        provider = provider_from_error(body)
                        retryable = retryable_status(status)
                        if not retryable:
                            r.raise_for_status()
                    else:
                        data = body.get("data", {}) or {} if isinstance(body, dict) else {}
                        return {
                            "usage": float(data.get("usage") or 0.0),
                            "limit": data.get("limit"),
                            "limit_remaining": data.get("limit_remaining"),
                            "label": data.get("label"),
                        }
                if attempt >= self.max_attempts:
                    last_error = RuntimeError(f"key usage request failed after {self.max_attempts} attempts: {reason}")
                    break
                delay = retry_delay(attempt=attempt, base_s=self.retry_base_s,
                                    max_s=self.retry_max_s, retry_after=retry_after,
                                    honor_retry_after=self.honor_retry_after,
                                    random_fn=self._random)
                self.retry_wait_s += delay
                if self.logger:
                    self.logger.log("llm_retry", {"n": f"key-usage-{n}", "attempt": attempt,
                                                   "status_code": status, "reason": reason,
                                                   "sleep_s": round(delay, 3),
                                                   "retry_after": retry_after, "provider": provider,
                                                   "request": "key_usage"})
                self._sleep(delay)
            if not endpoint_missing and last_error is not None:
                raise last_error
        raise RuntimeError("OpenRouter key-info endpoint not found")


# ---------------------------------------------------------------- meter
class CostMeter:
    def __init__(
        self,
        agent_keys: KeyUsageClient,
        repro_keys: KeyUsageClient,
        logger: TraceLogger | None = None,
        settle_seconds: float = 10.0,
        settle_polls: int = 6,
        mismatch_tolerance_usd: float = 0.01,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.agent_keys = agent_keys
        self.repro_keys = repro_keys
        self.logger = logger
        self.settle_seconds = settle_seconds
        self.settle_polls = settle_polls
        self.mismatch_tolerance_usd = mismatch_tolerance_usd
        self._sleep = sleep
        self.calls: list[LLMCallCost] = []
        self.snapshots: dict[str, dict[str, Any]] = {}

    @property
    def retry_wait_s(self) -> float:
        return round(float(getattr(self.agent_keys, "retry_wait_s", 0.0))
                     + float(getattr(self.repro_keys, "retry_wait_s", 0.0)), 3)

    # ---- agent calls
    def record_agent_call(self, resp: dict[str, Any], phase: str) -> LLMCallCost:
        c = parse_usage(resp, phase)
        self.calls.append(c)
        if self.logger:
            self.logger.log("agent_llm_usage", asdict(c))
        return c

    def agent_cost_from_calls(self, phase: str | None = None) -> float:
        return round(sum(c.cost_usd or 0.0 for c in self.calls
                         if phase is None or c.phase == phase), 6)

    def agent_tokens(self) -> dict[str, int]:
        return {
            "prompt": sum(c.prompt_tokens for c in self.calls),
            "completion": sum(c.completion_tokens for c in self.calls),
            "reasoning": sum(c.reasoning_tokens for c in self.calls),
            "cached": sum(c.cached_tokens for c in self.calls),
            "calls": len(self.calls),
            "calls_missing_cost": sum(1 for c in self.calls if c.cost_usd is None),
        }

    # ---- key snapshots
    def _read(self, client: KeyUsageClient, settle: bool) -> dict[str, Any]:
        v = client.usage()
        if not settle:
            return {**v, "settled": None}
        stable = 0
        for _ in range(self.settle_polls):
            self._sleep(self.settle_seconds)
            v2 = client.usage()
            stable = stable + 1 if abs(v2["usage"] - v["usage"]) < 1e-9 else 0
            v = v2
            if stable >= 2:
                return {**v, "settled": True}
        return {**v, "settled": False}

    def snapshot(self, label: str, settle: bool = True) -> dict[str, Any]:
        """settle=False for start-of-run; True when closing a phase."""
        snap = {
            "ts": utc_now(),
            "agent": self._read(self.agent_keys, settle),
            "repro": self._read(self.repro_keys, settle),
        }
        self.snapshots[label] = snap
        if self.logger:
            self.logger.log("cost_snapshot", {"label": label, **snap})
            for side in ("agent", "repro"):
                if snap[side]["settled"] is False:
                    self.logger.error("cost_meter", f"{side} key usage did not settle at '{label}'")
        return snap

    def finalize(self, start_label: str, end_label: str) -> dict[str, Any]:
        """Wait until the agent key's spend covers the per-call costs, then snapshot.

        This closes the gap seen in the live check: the key total can lag behind the
        per-call sum. Only the agent side is waited for; the repro side is covered
        by the stability check in _read.
        """
        start_usage = self.snapshots[start_label]["agent"]["usage"]
        expected = self.agent_cost_from_calls()
        v = self.agent_keys.usage()
        for _ in range(self.settle_polls):
            if v["usage"] - start_usage >= expected - self.mismatch_tolerance_usd:
                break
            self._sleep(self.settle_seconds)
            v = self.agent_keys.usage()
        return self.snapshot(end_label, settle=True)

    def delta(self, start: str, end: str) -> dict[str, Any]:
        a, b = self.snapshots[start], self.snapshots[end]
        return {
            "agent_usd": round(b["agent"]["usage"] - a["agent"]["usage"], 6),
            "repro_usd": round(b["repro"]["usage"] - a["repro"]["usage"], 6),
            "settled": bool(b["agent"]["settled"] is not False and b["repro"]["settled"] is not False),
        }

    # ---- smoke-run projection
    @staticmethod
    def project_full_cost(smoke_repro_usd: float, n_smoke: int, n_full: int,
                          fraction: float = 1.0) -> dict[str, Any]:
        """Linear projection of reproduced-model cost from the smoke run."""
        if n_smoke <= 0:
            raise ValueError("n_smoke must be > 0")
        per_entry = smoke_repro_usd / n_smoke
        n_target = round(n_full * fraction)
        return {
            "per_entry_usd": round(per_entry, 6),
            "n_entries": n_target,
            "projected_repro_usd": round(per_entry * n_target, 4),
            "method": "linear extrapolation from smoke run (estimate; response lengths vary by scenario)",
        }

    # ---- final summary
    def summary(self, start: str = "run_start", end: str = "run_end") -> dict[str, Any]:
        d = self.delta(start, end)
        from_calls = self.agent_cost_from_calls()
        mismatch = abs(from_calls - d["agent_usd"])
        out = {
            "agent_llm": {
                "cost_usd_key_delta": d["agent_usd"],
                "cost_usd_sum_of_calls": from_calls,
                "tokens": self.agent_tokens(),
                "cross_check_ok": mismatch <= self.mismatch_tolerance_usd,
            },
            "reproduced_model": {"cost_usd_key_delta": d["repro_usd"]},
            "total_usd": round(d["agent_usd"] + d["repro_usd"], 6),
            "snapshots_settled": d["settled"],
            "key_usage_retry_wait_s": self.retry_wait_s,   # run total: run_summary.retry_wait_s
        }
        if self.logger:
            self.logger.log("cost_summary", out)
        return out
