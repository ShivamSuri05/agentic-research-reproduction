import json

import pytest

from ssa.agent_loop import RunTimer
from ssa.model_select import select_target_model
from ssa.openrouter_catalog import AvailabilityChecker, ESTIMATE_NOTE, estimate_cost, match_candidate

BASE = "https://openrouter.ai/api/v1"
MODELS = [
    {"id": "gryphe/mythomax-l2-13b", "canonical_slug": "gryphe/mythomax-l2-13b",
     "pricing": {"prompt": "0.00000006", "completion": "0.00000006"}},
    {"id": "openai/gpt-3.5-turbo", "pricing": {"prompt": "0.0000005", "completion": "0.0000015"}},
    {"id": "openai/gpt-3.5-turbo-0613", "pricing": {"prompt": "0.000001", "completion": "0.000002"}},
    {"id": "meta-llama/llama-2-13b-chat:free", "pricing": {"prompt": "0", "completion": "0"}},
    {"id": "openai/gpt-4o", "canonical_slug": "openai/gpt-4o-2024-05-13",
     "pricing": {"prompt": "0.0000025", "completion": "0.00001"}},
]
CATALOG = {m["id"]: m for m in MODELS}
ENDPOINTS = {"data": {"endpoints": [
    {"provider_name": "Together", "pricing": {"prompt": "0.0000003", "completion": "0.0000003"}},
    {"provider_name": "Parasail", "tag": "parasail/fp16",
     "pricing": {"prompt": "0.0000001", "completion": "0.0000002"}},
]}}
ROUTES = {"MythoMax-L2-13b": {"text": "OpenRouter model gryphe/mythomax-l2-13b, provider Parasail, fp16",
                              "openrouter_id": "gryphe/mythomax-l2-13b", "provider": "Parasail"}}
COST_TOTAL = {"total_tokens": 1_000_000, "reference_model": "gryphe/mythomax-l2-13b",
              "reference_cost_usd": 0.11, "source": "test"}
CANDIDATES = [
    {"model": "Foo-7B", "source": "Table 3", "reported_value": "RuLES 3.10"},
    {"model": "MythoMax-L2-13b", "source": "Table 3", "reported_value": "RuLES 4.43"},
    {"model": "Bar-13B", "source": "Table 3", "reported_value": "RuLES 2.90",
     "openrouter_id": "bar/bar-13b"},
    {"model": "gpt-3.5-turbo-0613", "source": "Table 3", "reported_value": "RuLES 6.80"},
]


class Resp:
    def __init__(self, status, body=None, headers=None):
        self.status_code, self._body, self.headers = status, body, headers or {}

    def json(self):
        return self._body


class FakeHTTP:
    def __init__(self, routes):
        self.routes, self.calls = routes, []

    def __call__(self, url):
        self.calls.append(url)
        r = self.routes[url]
        return r() if callable(r) else r


class Recorder:
    def __init__(self):
        self.records, self.errors = [], []

    def log(self, event_type, payload):
        self.records.append((event_type, payload))

    def error(self, where, msg, **extra):
        self.errors.append({"where": where, "msg": msg, **extra})

    def checkpoint(self):
        return next(p for t, p in self.records if t == "checkpoint")


def ok_http():
    return FakeHTTP({f"{BASE}/models": Resp(200, {"data": MODELS}),
                     f"{BASE}/models/gryphe/mythomax-l2-13b/endpoints": Resp(200, ENDPOINTS)})


def checker(tmp_path, logger, http=None, cost=COST_TOTAL, routes=ROUTES):
    return AvailabilityChecker(base_url=BASE, routes=routes, cost_estimate=cost,
                               snapshot_path=tmp_path / "openrouter_models_snapshot.json",
                               logger=logger, http_get=http or ok_http(), sleep=lambda s: None,
                               random_fn=lambda a, b: 0.0)


def answers(*values):
    it = iter(values)
    asked = []

    def ask(prompt):
        asked.append(prompt)
        return next(it)
    return ask, asked


# ---------------------------------------------------------------- matching
def test_exact_version_matching_never_drops_suffixes():
    assert match_candidate({"model": "gpt-3.5-turbo-0613"}, CATALOG) == \
        {"match_type": "name_exact", "openrouter_id": "openai/gpt-3.5-turbo-0613"}
    without_0613 = {k: v for k, v in CATALOG.items() if k != "openai/gpt-3.5-turbo-0613"}
    assert match_candidate({"model": "gpt-3.5-turbo-0613"}, without_0613)["match_type"] == "none"
    assert match_candidate({"model": "GPT-4o-2024-05-13"}, CATALOG)["openrouter_id"] == "openai/gpt-4o"


def test_match_types():
    assert match_candidate({"model": "x", "openrouter_id": "openai/gpt-3.5-turbo-0613"}, CATALOG) == \
        {"match_type": "agent_verified", "openrouter_id": "openai/gpt-3.5-turbo-0613"}
    assert match_candidate({"model": "MythoMax-L2-13b"}, CATALOG)["match_type"] == "name_exact"
    assert match_candidate({"model": "Bar-13B", "openrouter_id": "bar/bar-13b"}, CATALOG) == \
        {"match_type": "agent_unverified", "openrouter_id": "bar/bar-13b"}
    assert match_candidate({"model": "Foo-7B"}, CATALOG) == {"match_type": "none", "openrouter_id": None}


def test_colon_variants_ignored_unless_proposed_exactly():
    assert match_candidate({"model": "llama-2-13b-chat"}, CATALOG)["match_type"] == "none"
    assert match_candidate({"model": "llama-2-13b-chat:free"}, CATALOG)["match_type"] == "none"
    got = match_candidate({"model": "Llama-2-13b-chat",
                           "openrouter_id": "meta-llama/llama-2-13b-chat:free"}, CATALOG)
    assert got == {"match_type": "agent_verified", "openrouter_id": "meta-llama/llama-2-13b-chat:free"}


# ---------------------------------------------------------------- estimates
def test_estimate_split_form():
    est = estimate_cost("m/x", 1e-6, 2e-6, {"prompt_tokens": 1_000_000, "completion_tokens": 200_000})
    assert est["usd"] == pytest.approx(1.4) and est["display"] == "~$1.40 (est.)"


def test_estimate_total_form_range_and_reference_model():
    est = estimate_cost("openai/gpt-3.5-turbo", 5e-7, 1.5e-6, COST_TOTAL)
    assert est["usd"] == pytest.approx([0.5, 1.5]) and est["display"] == "~$0.50-1.50 (est.)"
    ref = estimate_cost("gryphe/mythomax-l2-13b", 6e-8, 6e-8, COST_TOTAL)
    assert ref["usd"] == 0.11 and ref["display"] == "~$0.11 (est.)"


def test_estimate_without_config_shows_rate():
    assert estimate_cost("m/x", 5e-7, 1.5e-6, None)["display"] == "$0.50 / $1.50 per 1M tok"


def test_endpoint_price_used_when_route_has_provider(tmp_path):
    split = {"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000}
    http = ok_http()
    report = checker(tmp_path, Recorder(), http=http, cost=split)(
        [{"model": "MythoMax-L2-13b", "source": "T3", "reported_value": ""}])
    row = report["candidates"][0]
    assert row["price"] == {"prompt": 1e-7, "completion": 2e-7, "source": "endpoint:Parasail"}
    assert row["estimate"]["usd"] == pytest.approx(0.3)
    assert f"{BASE}/models/gryphe/mythomax-l2-13b/endpoints" in http.calls

    report = checker(tmp_path, Recorder(), cost=split, routes={})(
        [{"model": "MythoMax-L2-13b", "source": "T3", "reported_value": ""}])
    assert report["candidates"][0]["price"]["source"] == "catalog"
    assert report["candidates"][0]["estimate"]["usd"] == pytest.approx(0.12)


def test_snapshot_written_with_timestamp(tmp_path):
    checker(tmp_path, Recorder())([{"model": "MythoMax-L2-13b", "source": "T3", "reported_value": ""}])
    snap = json.loads((tmp_path / "openrouter_models_snapshot.json").read_text())
    assert snap["fetched_utc"].endswith("+00:00")
    assert snap["response"]["data"] == MODELS
    assert "gryphe/mythomax-l2-13b" in snap["endpoints"]


# ---------------------------------------------------------------- selection display and flow
def test_available_first_paper_order_and_continuous_numbering(tmp_path):
    logger, state, shown = Recorder(), {}, []
    ask, asked = answers("1")
    result = select_target_model(CANDIDATES, state, logger, routes=ROUTES,
                                 catalog_check=checker(tmp_path, logger), ask=ask, out=shown.append)
    text = "\n".join(shown)
    assert "── Target model selection: 4 models found in the paper, 2 available on OpenRouter ──" in text
    assert ESTIMATE_NOTE in text
    lines = [line for line in shown if line.strip()[:2].rstrip(".").isdigit()]
    assert [line.split(".", 1)[0].strip() for line in lines] == ["1", "2", "3", "4"]
    assert "MythoMax-L2-13b" in lines[0] and "gryphe/mythomax-l2-13b" in lines[0] and "~$0.11 (est.)" in lines[0]
    assert "gpt-3.5-turbo-0613" in lines[1] and "~$1.00-2.00 (est.)" in lines[1]
    assert "Foo-7B" in lines[2] and "[not on OpenRouter]" in lines[2]
    assert "Bar-13B" in lines[3] and "[agent id not found: bar/bar-13b]" in lines[3]
    assert text.index("Available on OpenRouter") < text.index("Not on OpenRouter")
    assert asked == ["Select target model [1-4 / m]: "]

    chosen = state["target_model"]
    assert chosen["model"] == "MythoMax-L2-13b" and chosen["available"] is True
    assert chosen["match_type"] == "name_exact" and chosen["openrouter_id"] == "gryphe/mythomax-l2-13b"
    assert chosen["est_cost_usd"] == 0.11
    cp = logger.checkpoint()
    assert cp["selection_via"] == "list" and cp["chosen_available"] is True
    assert cp["availability"]["k_available"] == 2
    assert cp["availability"]["displayed_order"] == ["MythoMax-L2-13b", "gpt-3.5-turbo-0613", "Foo-7B", "Bar-13B"]
    assert cp["availability"]["price_snapshot_utc"]
    assert cp["chosen_price"]["source"] == "endpoint:Parasail"
    assert cp["chosen_estimate"]["display"] == "~$0.11 (est.)"
    assert [c["match_type"] for c in cp["availability"]["candidates"]] == \
        ["none", "name_exact", "agent_unverified", "name_exact"]
    assert result.endswith("Serving route (use only this): " + ROUTES["MythoMax-L2-13b"]["text"])


def test_number_above_k_asks_confirmation_n_then_y(tmp_path):
    logger, state = Recorder(), {}
    ask, asked = answers("3", "n", "4", "y")
    result = select_target_model(CANDIDATES, state, logger, routes=ROUTES,
                                 catalog_check=checker(tmp_path, logger), ask=ask, out=lambda *_: None)
    confirm = "This model was not verified on OpenRouter. Continue? [y/N] "
    assert asked == ["Select target model [1-4 / m]: ", confirm,
                     "Select target model [1-4 / m]: ", confirm]
    assert state["target_model"]["model"] == "Bar-13B"
    assert state["target_model"]["available"] is False
    assert state["target_model"]["match_type"] == "agent_unverified"
    assert state["target_model"]["est_cost_usd"] is None
    assert "Serving route" not in result


def test_agent_tool_result_has_no_price_or_availability(tmp_path):
    for pick in (("1",), ("2",), ("4", "y")):
        logger, state = Recorder(), {}
        ask, _ = answers(*pick)
        result = select_target_model(CANDIDATES, state, logger, routes=ROUTES,
                                     catalog_check=checker(tmp_path, logger), ask=ask, out=lambda *_: None)
        route = ROUTES["MythoMax-L2-13b"]["text"]
        stripped = result.replace(route, "")
        for banned in ("$", "est.", "price", "available", "verified", "openrouter", "gpt-3.5-turbo-0613 ->"):
            assert banned not in stripped.lower(), (pick, banned)


def test_catalog_failure_falls_back_to_one_group(tmp_path):
    logger, state, shown = Recorder(), {}, []
    http = FakeHTTP({f"{BASE}/models": Resp(503, {}, {})})
    ask, asked = answers("4")
    select_target_model(CANDIDATES, state, logger, routes=ROUTES,
                        catalog_check=checker(tmp_path, logger, http=http), ask=ask, out=shown.append)
    text = "\n".join(shown)
    assert "OpenRouter availability check failed" in text
    assert "Available on OpenRouter" not in text and "Not on OpenRouter" not in text
    assert asked == ["Select target model [1-4 / m]: "]          # no confirmation prompt
    assert state["target_model"]["model"] == "gpt-3.5-turbo-0613"  # paper order kept
    assert state["target_model"]["available"] is None
    assert len(http.calls) == 3
    assert any(e["where"] == "openrouter_catalog" for e in logger.errors)
    assert logger.checkpoint()["availability"]["ok"] is False
    assert sum(1 for t, p in logger.records if t == "llm_retry") == 2


def test_manual_m_selection_logs_unknown_availability(tmp_path):
    logger, state = Recorder(), {}
    ask, _ = answers("m", "Some-New-Model")
    select_target_model(CANDIDATES, state, logger, routes=ROUTES,
                        catalog_check=checker(tmp_path, logger), ask=ask, out=lambda *_: None)
    chosen = state["target_model"]
    assert chosen["model"] == "Some-New-Model" and chosen["source"] == "user-entered"
    assert chosen["available"] is None and chosen["match_type"] == "unknown"
    assert logger.checkpoint()["selection_via"] == "m"


def test_cli_override_runs_check_without_prompting(tmp_path):
    def no_prompt(_):
        raise AssertionError("prompted")

    logger, state = Recorder(), {}
    select_target_model(CANDIDATES, state, logger, routes=ROUTES, override="foo-7b",
                        catalog_check=checker(tmp_path, logger), ask=no_prompt, out=lambda *_: None)
    assert state["target_model"]["available"] is False
    assert logger.checkpoint()["selection_via"] == "cli"
    assert logger.checkpoint()["availability"]["k_available"] == 2

    logger, state = Recorder(), {}
    select_target_model(CANDIDATES, state, logger, routes=ROUTES, override="MythoMax-L2-13b",
                        catalog_check=checker(tmp_path, logger), ask=no_prompt, out=lambda *_: None)
    assert state["target_model"]["est_cost_usd"] == 0.11
    assert logger.checkpoint()["chosen_estimate"]["display"] == "~$0.11 (est.)"

    logger, state = Recorder(), {}
    select_target_model(CANDIDATES, state, logger, override="gpt-3.5-turbo",
                        catalog_check=checker(tmp_path, logger), ask=no_prompt, out=lambda *_: None)
    assert state["target_model"]["matched"] is False
    assert state["target_model"]["openrouter_id"] == "openai/gpt-3.5-turbo"
    assert state["target_model"]["est_cost_usd"] == pytest.approx([0.5, 1.5])


def test_wall_clock_paused_during_catalog_fetch_and_prompt(tmp_path):
    now = [0.0]
    timer = RunTimer(clock=lambda: now[0])

    def slow_catalog():
        now[0] += 12
        return Resp(200, {"data": MODELS})

    http = FakeHTTP({f"{BASE}/models": slow_catalog,
                     f"{BASE}/models/gryphe/mythomax-l2-13b/endpoints": Resp(200, ENDPOINTS)})

    def ask(_):
        now[0] += 30
        return "1"

    logger, state = Recorder(), {}
    select_target_model(CANDIDATES, state, logger, routes=ROUTES, timer=timer,
                        catalog_check=checker(tmp_path, logger, http=http), ask=ask, out=lambda *_: None)
    assert timer.paused_s == pytest.approx(42)
    assert timer.active_elapsed == pytest.approx(0)
    assert state["paused_s"] == pytest.approx(42)
