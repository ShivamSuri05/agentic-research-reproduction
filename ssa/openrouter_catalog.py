"""OpenRouter model catalog lookup and cost estimate for the target-model checkpoint.

Runs on the host (never inside the sandbox); the public endpoints need no API key.
Reusable by the single- and multi-agent harnesses.
"""
from __future__ import annotations

import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import httpx

from .model_select import clean_model_name
from .retry import retry_delay, retryable_status

CATALOG_RETRY = {"max_attempts": 3, "base_s": 1, "max_s": 5, "honor_retry_after": True}
ESTIMATE_NOTE = ("Estimate assumes the same token volume as the reference run; "
                 "real cost can differ (tokenizer, answer length).")


class CatalogError(RuntimeError):
    pass


def route_info(model: str, routes: dict[str, Any] | None) -> dict[str, Any] | None:
    """Serving route for a model, normalized to {text, openrouter_id?, provider?}."""
    target = clean_model_name(model).casefold()
    for name, route in (routes or {}).items():
        if clean_model_name(name).casefold() == target:
            return dict(route) if isinstance(route, dict) else {"text": str(route)}
    return None


def get_json(url: str, *, http_get: Callable[[str], Any], retry_cfg: dict[str, Any] | None = None,
             sleep: Callable[[float], None] = time.sleep,
             random_fn: Callable[[float, float], float] = random.uniform,
             logger: Any = None, request: str = "openrouter_catalog") -> Any:
    cfg = {**CATALOG_RETRY, **(retry_cfg or {})}
    attempts = max(1, int(cfg["max_attempts"]))
    for attempt in range(1, attempts + 1):
        retry_after = None
        status = None
        try:
            r = http_get(url)
        except httpx.TransportError as exc:
            reason = f"{type(exc).__name__}: {exc}"
        else:
            status = r.status_code
            if status < 400:
                try:
                    return r.json()
                except ValueError as exc:
                    raise CatalogError(f"{url}: response is not JSON") from exc
            reason = f"HTTP {status}"
            retry_after = r.headers.get("Retry-After")
            if not retryable_status(status):
                raise CatalogError(f"{url}: {reason}")
        if attempt >= attempts:
            raise CatalogError(f"{url}: failed after {attempts} attempts ({reason})")
        delay = retry_delay(attempt=attempt, base_s=float(cfg["base_s"]), max_s=float(cfg["max_s"]),
                            retry_after=retry_after, honor_retry_after=bool(cfg["honor_retry_after"]),
                            random_fn=random_fn)
        if logger:
            logger.log("llm_retry", {"n": request, "attempt": attempt, "status_code": status,
                                     "reason": reason, "sleep_s": round(delay, 3),
                                     "retry_after": retry_after, "provider": None,
                                     "request": request})
        sleep(delay)
    raise CatalogError(f"{url}: no attempts made")


def match_candidate(candidate: dict[str, Any], models: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Exact matching only: version and date suffixes are never dropped."""
    proposed = str(candidate.get("openrouter_id") or "").strip()
    if proposed and proposed in models:
        return {"match_type": "agent_verified", "openrouter_id": proposed}
    name = clean_model_name(candidate.get("model", "")).casefold()
    if name:
        for model_id, model in models.items():
            if ":" in model_id:
                continue
            canonical = str(model.get("canonical_slug") or "")
            slugs = {model_id.split("/", 1)[-1].casefold()}
            if canonical and ":" not in canonical:
                slugs.add(canonical.split("/", 1)[-1].casefold())
            if name in slugs:
                return {"match_type": "name_exact", "openrouter_id": model_id}
    if proposed:
        return {"match_type": "agent_unverified", "openrouter_id": proposed}
    return {"match_type": "none", "openrouter_id": None}


def _price_pair(pricing: Any) -> tuple[float, float] | None:
    try:
        return float(pricing["prompt"]), float(pricing["completion"])
    except (TypeError, KeyError, ValueError):
        return None


def _usd(x: float) -> str:
    return f"{x:.2f}" if x < 100 else f"{x:.0f}"


def estimate_cost(model_id: str, prompt_price: float, completion_price: float,
                  cost_cfg: dict[str, Any] | None) -> dict[str, Any]:
    """Prices are USD per token. Returns {usd, display, basis}; usd is a number, [low, high] or None."""
    cfg = cost_cfg or {}
    if "prompt_tokens" in cfg and "completion_tokens" in cfg:
        usd = int(cfg["prompt_tokens"]) * prompt_price + int(cfg["completion_tokens"]) * completion_price
        return {"usd": usd, "display": f"~${_usd(usd)} (est.)", "basis": "split"}
    if "total_tokens" in cfg:
        if cfg.get("reference_model") == model_id and cfg.get("reference_cost_usd") is not None:
            usd = float(cfg["reference_cost_usd"])
            return {"usd": usd, "display": f"~${_usd(usd)} (est.)", "basis": "reference_run"}
        total = int(cfg["total_tokens"])
        low = total * min(prompt_price, completion_price)
        high = total * max(prompt_price, completion_price)
        return {"usd": [low, high], "display": f"~${_usd(low)}-{_usd(high)} (est.)",
                "basis": "total_range"}
    return {"usd": None, "basis": "rate",
            "display": f"${_usd(prompt_price * 1e6)} / ${_usd(completion_price * 1e6)} per 1M tok"}


class AvailabilityChecker:
    """Callable used by select_target_model: annotates candidates with availability and cost."""

    def __init__(self, *, base_url: str = "https://openrouter.ai/api/v1",
                 routes: dict[str, Any] | None = None, cost_estimate: dict[str, Any] | None = None,
                 snapshot_path: Path | str | None = None, logger: Any = None,
                 http_get: Callable[[str], Any] | None = None, retry_cfg: dict[str, Any] | None = None,
                 sleep: Callable[[float], None] = time.sleep,
                 random_fn: Callable[[float, float], float] = random.uniform,
                 now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> None:
        self.base_url = base_url.rstrip("/")
        self.routes = routes or {}
        self.cost_estimate = cost_estimate
        self.snapshot_path = Path(snapshot_path) if snapshot_path else None
        self.logger = logger
        self._http_get = http_get or (lambda url: httpx.get(url, timeout=30))
        self.retry_cfg = retry_cfg
        self._sleep = sleep
        self._random = random_fn
        self._now = now
        self._snapshot: dict[str, Any] = {}
        self._models: dict[str, dict[str, Any]] | None = None

    def _get(self, url: str, request: str) -> Any:
        return get_json(url, http_get=self._http_get, retry_cfg=self.retry_cfg, sleep=self._sleep,
                        random_fn=self._random, logger=self.logger, request=request)

    def _save_snapshot(self) -> None:
        if self.snapshot_path:
            self.snapshot_path.parent.mkdir(parents=True, exist_ok=True)
            self.snapshot_path.write_text(json.dumps(self._snapshot, indent=2), encoding="utf-8")

    def _error(self, msg: str, **extra: Any) -> None:
        if self.logger:
            self.logger.error("openrouter_catalog", msg, **extra)

    def _price(self, model_id: str, model: dict[str, Any], route: dict[str, Any] | None) -> dict | None:
        provider = (route or {}).get("provider")
        if provider:
            price_id = route.get("openrouter_id") or model_id
            try:
                data = self._get(f"{self.base_url}/models/{price_id}/endpoints", "openrouter_endpoints")
                self._snapshot.setdefault("endpoints", {})[price_id] = data
                self._save_snapshot()
                endpoints = (data.get("data") or {}).get("endpoints") or []
                for ep in endpoints:
                    names = {str(ep.get("provider_name") or "").casefold(),
                             str(ep.get("tag") or "").split("/", 1)[0].casefold()}
                    pair = _price_pair(ep.get("pricing"))
                    if provider.casefold() in names and pair:
                        return {"prompt": pair[0], "completion": pair[1],
                                "source": f"endpoint:{ep.get('provider_name') or provider}"}
                self._error("provider not found in endpoints; using catalog price",
                            openrouter_id=price_id, provider=provider)
            except (CatalogError, AttributeError) as exc:
                self._error("endpoint price lookup failed; using catalog price",
                            openrouter_id=price_id, provider=provider, exception=repr(exc))
        pair = _price_pair(model.get("pricing"))
        return {"prompt": pair[0], "completion": pair[1], "source": "catalog"} if pair else None

    def annotate(self, options: list[dict[str, Any]], models: dict[str, dict[str, Any]]) -> list[dict]:
        rows = []
        for option in options:
            m = match_candidate(option, models)
            available = m["match_type"] in ("agent_verified", "name_exact")
            row = {"model": option["model"], **m, "available": available,
                   "proposed_id": option.get("openrouter_id") or None, "price": None, "estimate": None}
            if available:
                price = self._price(m["openrouter_id"], models[m["openrouter_id"]],
                                    route_info(option["model"], self.routes))
                row["price"] = price
                if price:
                    row["estimate"] = estimate_cost(m["openrouter_id"], price["prompt"],
                                                    price["completion"], self.cost_estimate)
            rows.append(row)
        return rows

    def __call__(self, options: list[dict[str, Any]]) -> dict[str, Any]:
        url = f"{self.base_url}/models"
        report: dict[str, Any] = {"ok": False, "error": None, "fetched_utc": None,
                                  "snapshot_file": str(self.snapshot_path) if self.snapshot_path else None,
                                  "note": ESTIMATE_NOTE, "cost_estimate": self.cost_estimate,
                                  "candidates": []}
        try:
            raw = self._get(url, "openrouter_models")
            models = {str(m["id"]): m for m in raw["data"]}
        except (CatalogError, KeyError, TypeError) as exc:
            report["error"] = f"{type(exc).__name__}: {exc}"
            self._error("OpenRouter availability check failed", exception=report["error"])
            report["candidates"] = [{"model": o["model"], "match_type": None, "openrouter_id": None,
                                     "available": None, "proposed_id": o.get("openrouter_id") or None,
                                     "price": None, "estimate": None} for o in options]
            return report
        report["fetched_utc"] = self._now().isoformat()
        self._snapshot = {"fetched_utc": report["fetched_utc"], "url": url, "response": raw}
        self._save_snapshot()
        self._models = models
        report["ok"] = True
        report["candidates"] = self.annotate(options, models)
        return report

    def lookup(self, option: dict[str, Any]) -> dict[str, Any] | None:
        """Annotate one extra candidate (e.g. an unmatched CLI name) against the fetched catalog."""
        return self.annotate([option], self._models)[0] if self._models is not None else None
