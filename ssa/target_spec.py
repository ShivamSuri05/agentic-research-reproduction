"""What exactly is reproduced: model aliases, reported result (condition) and run scope.

Shared by the single- and multi-agent harnesses. After the user picks a model at the
select_target_model checkpoint, two further designed questions may follow:
  1. which reported result of that model, if the config lists several (condition);
  2. what share of the dataset to run, if the target defines a subset unit (scope).
The subset is sampled by the harness with a fixed seed, so it is identical across
systems and repeats. Paper-specific knowledge stays in config.yaml.
"""
from __future__ import annotations

import copy
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any, Callable

import yaml

from .model_select import clean_model_name, model_key
from .openrouter_catalog import estimate_cost

SUBSET_FILE = "subset.json"
SUBSET_WS_RELPATH = ".ssa/subset.json"
DEFAULT_UNIT_TEXT = "an example's index is its 0-based line position in the dataset file."


def load_target(cfg: dict[str, Any], target_id: str) -> dict[str, Any]:
    """Target block from config.yaml plus its answer keys from <answer_keys_dir>/<target_id>.yaml.

    Keys may also be inline in the target (tests); having both is an error.
    """
    target = copy.deepcopy(cfg["targets"][target_id])
    kdir = (cfg.get("paths") or {}).get("answer_keys_dir")
    path = Path(kdir).expanduser() / f"{target_id}.yaml" if kdir else None
    if path is not None and path.is_file():
        if "answer_keys" in target:
            raise ValueError(f"answer keys for {target_id} are in both config.yaml and {path}")
        raw = path.read_bytes()
        target["answer_keys"] = (yaml.safe_load(raw) or {}).get("answer_keys") or {}
        target["answer_keys_file"] = str(path)
        target["answer_keys_sha256"] = hashlib.sha256(raw).hexdigest()
    sub = target.get("subset") or {}
    if sub.get("ids_file"):         # sampling pool = an explicit id list, kept next to the answer keys
        ids_path = Path(kdir).expanduser() / sub["ids_file"] if kdir else Path(sub["ids_file"])
        raw = ids_path.read_bytes()
        pool_data = json.loads(raw)
        sub["_ids"] = list(pool_data["ids"])
        sub["_ids_sha256"] = hashlib.sha256(raw).hexdigest()
        if len(set(map(json.dumps, sub["_ids"]))) != len(sub["_ids"]):
            raise ValueError(f"{ids_path}: ids are not unique")
        strata = pool_data.get("strata")
        if strata is not None:      # optional: id -> stratum; sampling then draws the percent per stratum
            missing = [i for i in sub["_ids"] if str(i) not in strata]
            if missing:
                raise ValueError(f"{ids_path}: {len(missing)} ids have no stratum")
            sub["_strata"] = [str(strata[str(i)]) for i in sub["_ids"]]
    return target


def subset_grading_problems(target: dict[str, Any]) -> list[str]:
    """Answer keys that could not grade a subset correctly, for a target that offers one.

    A subset is gradable in predictions mode (per-example join) or for fixed-path outputs with
    scope_filter + scoring.subset_command. Anything else would score a subset with a
    full-benchmark scorer.
    """
    if not target.get("subset"):
        return []
    problems = []
    for model, value in (target.get("answer_keys") or {}).items():
        for key in (value if isinstance(value, list) else [value]):
            if "predictions" in key:
                continue
            if key.get("scope_filter") and (key.get("scoring") or {}).get("subset_command"):
                continue
            label = f"{model}" + (f" / {key['condition']}" if key.get("condition") else "")
            problems.append(f"{label}: the target has a subset block, but this answer key can only "
                            f"grade full runs (add a predictions block, or scope_filter + "
                            f"scoring.subset_command; see ADDING_A_PAPER.md)")
    return problems


def sample_indices(n_total: int, percent: float, seed: int) -> list[int]:
    k = max(1, round(n_total * percent / 100.0))
    return sorted(random.Random(seed).sample(range(n_total), k))


def sample_stratified(strata: list[str], percent: float, seed: int) -> list[int]:
    """Positions sampled within each stratum (at least one per stratum), deterministic for a seed."""
    groups: dict[str, list[int]] = {}
    for pos, s in enumerate(strata):
        groups.setdefault(s, []).append(pos)
    rng = random.Random(seed)
    picked: list[int] = []
    for s in sorted(groups):
        members = groups[s]
        k = min(len(members), max(1, round(len(members) * percent / 100.0)))
        picked.extend(rng.sample(members, k))
    return sorted(picked)


def _scale_estimate(est: dict[str, Any] | None, fraction: float) -> str | None:
    if not est or est.get("usd") is None:
        return None
    usd = est["usd"]
    if isinstance(usd, (list, tuple)):
        return f"~${usd[0] * fraction:.2f}-{usd[1] * fraction:.2f}"
    return f"~${usd * fraction:.2f}"


class TargetSpec:
    def __init__(self, target_id: str, target: dict[str, Any], *, default_seed: int = 42,
                 workspace: Path | str | None = None, run_dir: Path | str | None = None,
                 condition_override: str | None = None,
                 percent_override: float | None = None) -> None:
        self.target_id = target_id
        self.target = target
        self.default_seed = default_seed
        self.workspace = Path(workspace) if workspace else None
        self.run_dir = Path(run_dir) if run_dir else None
        self.condition_override = condition_override
        self.percent_override = percent_override

    # ------------------------------------------------------------ names
    def _known_models(self) -> list[str]:
        names = list(self.target.get("model_aliases") or {})
        names += list(self.target.get("answer_keys") or {})
        names += list(self.target.get("serving_routes") or {})
        return names

    def canonical(self, model: str) -> str:
        """Config name for a paper model (via aliases), or the cleaned input."""
        return self.resolve(model) or clean_model_name(model)

    def resolve(self, model: str | None, openrouter_id: str | None = None) -> str | None:
        """Configured model for an agent-written name, or None.

        Tries the whole name, then the catalogue id, then each bracketed part, so
        'GPT-3.5-Turbo (16K) (gpt-3.5-turbo-16k-0613)' resolves. Never strips text
        outside brackets: 'GPT-3.5-Turbo (16K)' must not become 'GPT-3.5-Turbo'.
        """
        tries = [model, openrouter_id, *re.findall(r"\(([^()]*)\)", str(model or ""))]
        aliases = self.target.get("model_aliases") or {}
        for t in tries:
            k = model_key(t) if t else ""
            if not k:
                continue
            for name in self._known_models():
                if model_key(name) == k:
                    return name
            for name, names in aliases.items():
                if any(model_key(a) == k for a in names or []):
                    return name
        return None

    def _configured_models(self) -> list[str]:
        return list(dict.fromkeys(self.target.get("answer_keys") or {}))

    def aliases(self, model: str) -> list[str]:
        canon = self.canonical(model)
        names = [canon, *((self.target.get("model_aliases") or {}).get(canon) or [])]
        return list(dict.fromkeys(n for n in names if n))

    def routes(self) -> dict[str, Any]:
        """serving_routes with every alias as an extra key (for name-based lookups)."""
        out = dict(self.target.get("serving_routes") or {})
        for name, route in list(out.items()):
            for alias in (self.target.get("model_aliases") or {}).get(name) or []:
                out.setdefault(alias, route)
        return out

    # ------------------------------------------------------------ answer keys
    def answer_keys(self, model: str) -> list[dict[str, Any]]:
        canon = model_key(self.canonical(model))
        for name, value in (self.target.get("answer_keys") or {}).items():
            if model_key(name) == canon:
                return list(value) if isinstance(value, list) else [value]
        return []

    def answer_key_for(self, model: str | None, condition: str | None = None) -> dict[str, Any] | None:
        if not model:
            return None
        entries = self.answer_keys(model)
        if condition is None:
            unlabelled = [e for e in entries if not e.get("condition")]
            return unlabelled[0] if len(entries) == 1 and unlabelled else None
        return next((e for e in entries if e.get("condition") == condition), None)

    # ------------------------------------------------------------ checkpoint questions
    def _map_model(self, name: str, configured: list[str], ask: Callable[[str], str],
                   out: Callable[..., None]) -> str | None:
        """Researcher maps an unrecognised agent-written name; never skipped silently."""
        out(f"\n  '{name}' does not match a configured model of this paper.")
        for i, m in enumerate(configured, 1):
            out(f"  {i:>3}. {m}")
        out("    n. none of these (no answer key; verdict will be no_answer_key)")
        while True:
            ans = ask(f"Which configured model is it? [1-{len(configured)} / n]: ").strip()
            if ans.isdigit() and 1 <= int(ans) <= len(configured):
                return configured[int(ans) - 1]
            if ans.casefold() == "n":
                return None
            out("  invalid input, try again")

    def _pick_condition(self, model: str, ask: Callable[[str], str],
                        out: Callable[..., None]) -> dict[str, Any] | None:
        entries = [e for e in self.answer_keys(model) if e.get("condition")]
        if not entries:
            return None

        def as_choice(e: dict[str, Any], via: str) -> dict[str, Any]:
            return {"label": e["condition"], "paper_value": e.get("paper_value"),
                    "reported_value": e.get("reported_value") or str(e.get("paper_value")),
                    "table_ref": (e.get("target") or {}).get("table_ref"), "via": via}

        if self.condition_override is not None:
            want = self.condition_override.strip()
            if want.isdigit() and 1 <= int(want) <= len(entries):
                return as_choice(entries[int(want) - 1], "cli")
            hit = next((e for e in entries if e["condition"].casefold() == want.casefold()), None)
            if hit is None:
                raise ValueError(f"--target-condition {want!r} matches no configured result for {model}")
            return as_choice(hit, "cli")

        out(f"\n── Result to reproduce for {self.canonical(model)} ({len(entries)} configured) ──")
        for i, e in enumerate(entries, 1):
            out(f"  {i:>3}. {e['condition']:<62} {e.get('reported_value') or e.get('paper_value')}")
        out("    o. other result (free text; no answer key, verdict will be no_answer_key)")
        while True:
            ans = ask(f"Select result [1-{len(entries)} / o]: ").strip()
            if ans.isdigit() and 1 <= int(ans) <= len(entries):
                return as_choice(entries[int(ans) - 1], "list")
            if ans.casefold() == "o":
                label = re.sub(r"\s+", " ", ask("Describe the result (table, condition, value): ")).strip()
                if label:
                    return {"label": label, "paper_value": None, "reported_value": "",
                            "table_ref": None, "via": "other"}
            out("  invalid input, try again")

    def _cost_estimate(self, row: dict[str, Any] | None,
                       condition: dict[str, Any] | None, model: str) -> dict[str, Any] | None:
        price = (row or {}).get("price")
        if not price:
            return None
        cfg = None
        if condition:
            entry = self.answer_key_for(model, condition["label"])
            cfg = (entry or {}).get("cost_estimate")
        cfg = cfg or self.target.get("cost_estimate")
        return estimate_cost(row.get("openrouter_id"), price["prompt"], price["completion"], cfg)

    def _pick_scope(self, est: dict[str, Any] | None, ask: Callable[[str], str],
                    out: Callable[..., None]) -> tuple[dict[str, Any], list[int] | None]:
        sub = self.target["subset"]
        pool = sub.get("_ids")
        n = len(pool) if pool is not None else int(sub["n_examples"])
        seed = int(sub.get("seed", self.default_seed))
        full = _scale_estimate(est, 1.0)
        if self.percent_override is not None:
            percent, via = float(self.percent_override), "cli"
            if not 0 < percent <= 100:
                raise ValueError("--subset-percent must be in (0, 100]")
        else:
            out(f"\n── Run scope: {n} examples per condition"
                + (" (pool: " + sub["ids_file"] + ")" if pool is not None else "")
                + (f", full run {full} (est.)" if full else "") + " ──")
            while True:
                ans = ask("Percent of examples to run (1-100) [100]: ").strip() or "100"
                try:
                    percent = float(ans.rstrip("%"))
                except ValueError:
                    percent = -1.0
                if 0 < percent <= 100:
                    via = "user"
                    break
                out("  invalid input, try again")
        if percent >= 100 and pool is None:
            return {"type": "full", "percent": 100.0, "n_total": n, "n_selected": n, "via": via}, None
        strata = sub.get("_strata")
        if percent >= 100:
            idx = list(range(n))
        elif strata is not None:
            idx = sample_stratified(strata, percent, seed)
        else:
            idx = sample_indices(n, percent, seed)
        scope = {"type": "subset", "percent": percent, "seed": seed, "n_total": n,
                 "n_selected": len(idx), "fraction": len(idx) / n, "via": via,
                 "sampling": ("stratified: random.Random(seed).sample within each stratum "
                              "(strata in sorted order, at least 1 each)" if strata is not None else
                              "uniform random without replacement (random.Random(seed).sample)"),
                 "est_cost": _scale_estimate(est, len(idx) / n)}
        if strata is not None:
            counts: dict[str, int] = {}
            for i in idx:
                counts[strata[i]] = counts.get(strata[i], 0) + 1
            scope["strata"] = dict(sorted(counts.items()))
        if pool is not None:
            scope.update(pool_file=sub["ids_file"], pool_sha256=sub["_ids_sha256"])
        if self.percent_override is None:
            out(f"  subset: {len(idx)} of {n} examples, seed {seed}"
                + (f", est. {scope['est_cost']}" if scope["est_cost"] else ""))
        return scope, idx

    def _write_subset(self, scope: dict[str, Any], idx: list[int]) -> None:
        payload = {"n_total": scope["n_total"], "n_selected": scope["n_selected"],
                   "percent": scope["percent"], "seed": scope["seed"]}
        pool = self.target["subset"].get("_ids")
        if pool is not None:        # positions in the pool are meaningless to the agent; give ids
            payload["ids"] = sorted((pool[i] for i in idx), key=lambda x: (str(type(x)), x))
        else:
            payload["indices"] = idx
        data = json.dumps(payload, indent=1).encode("utf-8")
        scope["sha256"] = hashlib.sha256(data).hexdigest()
        if self.run_dir:            # harness copy: the evaluator reads this one, never the agent's
            self.run_dir.mkdir(parents=True, exist_ok=True)
            (self.run_dir / SUBSET_FILE).write_bytes(data)
            scope["file"] = str(self.run_dir / SUBSET_FILE)
        if self.workspace:
            p = self.workspace / SUBSET_WS_RELPATH
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)

    def followup(self, choice: dict[str, Any], row: dict[str, Any] | None,
                 ask: Callable[[str], str], out: Callable[..., None]) -> dict[str, Any]:
        """Questions asked right after the model choice (inside the paused checkpoint)."""
        canon = self.resolve(choice["model"], choice.get("openrouter_id") or (row or {}).get("openrouter_id"))
        configured = self._configured_models()
        if canon is None and configured:
            canon = self._map_model(choice["model"], configured, ask, out)
        elif canon is not None and canon != choice["model"]:
            out(f"  '{choice['model']}' -> configured model '{canon}'")
        model = canon or choice["model"]
        result: dict[str, Any] = {"canonical_model": canon or clean_model_name(choice["model"]),
                                  "agent_text": "", "checkpoint_steps": []}
        steps = result["checkpoint_steps"]
        condition = self._pick_condition(model, ask, out) if canon else None
        if condition:
            result["condition"] = condition
            value = f", reported {condition['reported_value']}" if condition["reported_value"] else ""
            result["agent_text"] += (f" Target result: {condition['label']}{value}. Generate outputs "
                                     f"only for this result's condition.")
            steps.append({"name": "target_condition", "question": "Select result",
                          "answer": condition["label"], "via": condition["via"],
                          "n_options": len([e for e in self.answer_keys(model) if e.get("condition")])})
        else:
            steps.append(self._show_single_result(model if canon else None, out))
        if self.target.get("subset"):
            scope, idx = self._pick_scope(self._cost_estimate(row, condition, model), ask, out)
            if idx is not None:
                self._write_subset(scope, idx)
                unit = self.target["subset"].get("unit_text") or DEFAULT_UNIT_TEXT
                field = "ids" if self.target["subset"].get("_ids") is not None else "indices"
                what = ("example ids" if field == "ids" else "0-based example indices")
                share = (f"a random subset of {scope['n_selected']} of {scope['n_total']} examples "
                         f"({scope['percent']:g}%, seed {scope['seed']})" if scope["percent"] < 100
                         else f"a fixed set of {scope['n_selected']} examples")
                result["agent_text"] += (
                    f" Run scope (chosen by the user): {share}. The {what} are in "
                    f"/workspace/{SUBSET_WS_RELPATH} (field \"{field}\"); {unit} Generate outputs "
                    f"for exactly these examples and report the metric over them.")
            else:
                result["agent_text"] += " Run scope (chosen by the user): all examples."
            result["scope"] = scope
            steps.append({"name": "target_scope", "question": "Percent of examples to run",
                          "answer": scope["percent"], "via": scope["via"],
                          "n_selected": scope["n_selected"], "n_total": scope["n_total"]})
        else:
            out("\n── Run scope: full run (this paper defines no subset unit) ──")
            steps.append({"name": "target_scope", "question": "Percent of examples to run",
                          "answer": 100.0, "via": "not_configured",
                          "note": "no subset unit configured for this paper; full run"})
        # Fixed-path answer keys score files at a fixed location; say where (fact about the
        # authors' runner, not a method hint). Subset targets carry this in unit_text instead.
        if self.target.get("output_text"):
            result["agent_text"] += " " + str(self.target["output_text"]).strip()
        return result

    def _show_single_result(self, model: str | None, out: Callable[..., None]) -> dict[str, Any]:
        """Result step when there is nothing to choose: show it and return the checkpoint record."""
        entry = self.answer_key_for(model) if model else None
        if entry is None:
            out("\n── Result to reproduce: no configured result for this model "
                "(verdict will be no_answer_key) ──")
            return {"name": "target_condition", "question": "Select result", "answer": None,
                    "via": "none_configured", "n_options": 0}
        ref = (entry.get("target") or {}).get("table_ref") or "configured result"
        value = entry.get("reported_value") or entry.get("paper_value")
        out(f"\n── Result to reproduce: the only configured result for {self.canonical(model)}: "
            f"{ref}, paper value {value} ──")
        return {"name": "target_condition", "question": "Select result", "answer": ref,
                "via": "single_configured", "n_options": 1, "paper_value": entry.get("paper_value")}


def _load_subset(run_dir: Path | str) -> dict[str, Any] | None:
    p = Path(run_dir) / SUBSET_FILE
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def load_subset_indices(run_dir: Path | str) -> list[int] | None:
    s = _load_subset(run_dir)
    return [int(i) for i in s["indices"]] if s and "indices" in s else None


def load_subset_ids(run_dir: Path | str) -> list[Any] | None:
    s = _load_subset(run_dir)
    return list(s["ids"]) if s and "ids" in s else None
