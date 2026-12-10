# Adding a new paper to the harness

The agent is paper-agnostic: nothing paper-specific goes into its prompts or tools. To test a new paper, the researcher writes **two files** (no code changes in the normal case):

| File | What it defines | Seen by the agent? |
|---|---|---|
| `config.yaml` → `targets.<ID>` | where the paper and repo are, which models exist and how they are served, budget, optional subset | Only the serving-route `text`, and the scope text after the user's choice |
| `answer_keys/<ID>.yaml` | the paper's reported value(s) and how the evaluator re-scores the agent's raw outputs independently | **Never** (stored outside the sandbox) |

`<ID>` is the candidate ID used everywhere (e.g. `N32`). The two files are linked by that ID: `ssa/target_spec.py:load_target` reads `answer_keys/<ID>.yaml` for `targets.<ID>`.

Worked examples: **N27** (fixed output paths, one result per model), **N32** (agent-written outputs, several results per model, index subset), **N26** (id-pool subset, zipped reference, authors' outputs in the repo).

---

## 0. Prerequisites

- Stage 2 probe done (see `docs/04_rq1_screening/Stage_2_Probe_Plan.md`): target table/row/value, model identity check, scorer traced, cost per example measured.
- `candidates/<candidate_dir>/paper/` holds **exactly one** PDF.
- `candidates/<candidate_dir>/<repo_dir>` is a git checkout whose HEAD is the pinned commit (the workspace is built with `git archive` of that commit; working-tree edits are ignored).
- The model to reproduce is on OpenRouter under its **exact version** (e.g. `openai/gpt-4o-2024-05-13`, not `openai/gpt-4o`).

---

## 1. `config.yaml` → `targets.<ID>`

```yaml
targets:
  N99:
    name: Short paper name
    candidate_dir: N99_ShortName              # folder under paths.candidates_root
    paper_dir: paper                           # exactly one PDF inside
    repo_dir: source-code/<repo>               # git checkout at `commit`
    commit: abc1234                            # pinned commit (short or full)
    provide_paper_text: true                   # adds paper.txt (pdftotext) for the agent

    model_aliases:                             # optional: other names the agent may use
      "Model Name As In Paper": ["model-name-2024-01-01", "vendor/model-name-2024-01-01"]
      # matching = lower-case alphanumerics; version digits are kept, so a dated
      # alias never matches an undated name. Keys here, in serving_routes and in
      # answer_keys must use the same model name.

    serving_routes:                            # only `text` is shown to the agent
      "Model Name As In Paper":
        text: "OpenRouter model vendor/model-name-2024-01-01, provider <Provider>"
        openrouter_id: vendor/model-name-2024-01-01
        provider: <Provider>                   # used for the price lookup

    cost_estimate:                             # one full run; shown at model selection
      prompt_tokens: 1000000                   # measured in the Stage 2 smoke x number of examples
      completion_tokens: 200000
      source: "Stage 2 smoke <date>; excludes the agent's own test calls"
      # alternative form: total_tokens + reference_model + reference_cost_usd (see N27)

    subset:                                    # optional; only if a full run is too expensive
      n_examples: 1000                         # (a) index scope: 0-based line positions
      seed: 42
      unit_text: "an example's index is its 0-based line position in the dataset file."
      # (b) id-pool scope instead of n_examples (see N26):
      # ids_file: N99_pool.json                # in answer_keys/, {"ids": [...], ...metadata}
      # unit_text: "ids are the dataset's <id field> values."
```

Notes:
- Leave out `subset` and the researcher is never asked for a percent (full run, as N27); the scope step is still shown ("full run (this paper defines no subset unit)") and logged as a `target_scope` checkpoint record. Likewise, a model with a single configured result shows that result and logs a `target_condition` record without asking. Every paper goes through the same three steps (model → result → scope); the config only decides how many options each step has.
- Only define `subset` when the evaluator can score a subset correctly: either per-example outputs joined to a reference (mode B), or fixed-path outputs (mode A) with a `scope_filter` and a `scoring.subset_command` that uses the subset's own denominators (see N27). A scorer that divides by fixed full-benchmark totals must not be run on a subset as is. **Enforced:** `run_agent.py` / `run_mas.py` refuse to start if a target has `subset` but one of its answer keys can only grade full runs, and the evaluator returns `not_scorable` (instead of a wrong score) if a subset run reaches such a key.
- **Stratified pools (optional):** an `ids_file` may also contain `"strata": {id: stratum}`. The percent is then drawn within each stratum (at least 1 each, `random.Random(seed)`, strata in sorted order). Use it when the metric averages per-group scores (N27: suite × category). Pools without `strata` sample exactly as before (N26).
- **Subsets for fixed-path outputs (mode A), e.g. N27:**
  ```yaml
  scope_filter:
    id_format: "{parts[1]}/{stem}/{row[id]}"   # parts = path parts under repo/, stem = file name, row = JSON line
  scoring:
    command: "<authors' scorer>"               # used for full runs (100 %)
    subset_command: "python3 .ssa_eval/<helper>.py --subset {subset}"   # used only for proper subsets
    extra_files: {".ssa_eval/<helper>.py": "<helper file next to the answer keys>"}
  ```
  The evaluator keeps only rows whose id is selected (it reports dropped and duplicate rows, and coverage against `min_coverage`), writes the selected ids to `{subset}`, and copies the helper into the scoring sandbox. The helper must reproduce the authors' scorer output exactly when all examples are selected; check this offline (`scripts/check_n27_key.py --percent 10`).
- **One output file per example** (e.g. generated code, N17 `<problem>.<step>.py`): use `scope_filter: {unit: file, id_format: "{stem_parts[0]}"}`; whole files are kept or dropped, `{stem_parts[i]}` is the file stem split on ".", and coverage counts selected ids with at least one file (check: `scripts/check_n17_key.py`).
- `unit_text` is shown to the agent: describe only what an index/id *means*, never *why* the set was chosen or any hint about the reproduction.
- **A paper row with several reported numbers (e.g. N17 Table 2: subproblem 25.0 and main-problem 1.5) must name the metric to the agent.** With a single-result key the harness shows the result only to the researcher; the agent got the whole row and 4 of 6 counted N17 runs reported the other metric (F36). Configure one `condition` entry per reported number (a list, as for N32) or put the metric into the target's `output_text`.
- **Fixed-path keys (mode A) need an output-location sentence in `unit_text`.** The evaluator scores only the key's `required_outputs` (e.g. N27: `logs/<suite>/<model>/*.jsonl`), and the agent never sees the key. If nothing tells the agent where the authors' runner output must go, a planner may choose its own directory (N27 MAS pilot M6: `logs_subset/` → `missing_outputs`, no score). State the repo's *default* layout (a fact about the authors' runner, not a hint about the reproduction), e.g. N27: "Write the authors' runner outputs to its default layout logs/<suite>/<model_name>/<scenario>.jsonl …; other output directories are not collected." Predictions-mode keys (B) read `raw_outputs` and do not need this.
- **Targets without a `subset` block** have no `unit_text`; put the same sentence in the target's `output_text` (appended to the agent's checkpoint text for every run, e.g. N17: "Write the generated code to the authors' default layout eval_results/generated_code/<model>/without_background/<problem>.<step>.py …").
- Never put inference hints (templates, endpoints, stop strings, known pitfalls) anywhere the agent sees.

---

## 2. `answer_keys/<ID>.yaml`

One entry per model. A **single mapping** = one reported result for that model (no extra question at the checkpoint). A **list** = several reported results; each needs a `condition` label and the researcher picks one after the model.

```yaml
# Answer keys for N99 (<paper>). Values come from the paper, never from a run.
answer_keys:
  "Model Name As In Paper":
    - condition: "Table 3, setting X"          # label shown to the researcher and the agent
      reported_value: "61.2%"                  # display text
      paper_id: N99                            # must equal the target ID
      paper_value: 61.2                        # number printed in the paper (units as printed)
      metric: accuracy
      ci: binomial                             # optional: Wilson CI for per-example 0/1 metrics
      target:                                  # used only for the `target_correct` diagnostic
        table_ref: "Table 3, Model Name, setting X"
        accepted_condition_keywords: ["table 3"]          # all must appear in the agent's claim
        accepted_metric_keywords: ["accuracy", "exact match"]   # any may appear
      components: {}                           # optional diagnostics (sub-scores); ignored

      # --- how the evaluator finds the agent's raw outputs: choose ONE ---------------
      # (A) the repo's own runner writes fixed paths (N27):
      # required_outputs:
      #   - logs/<suite>/<model>/*.jsonl        # globs relative to repo/, written during the run

      # (B) per-example outputs the agent names in result.json -> raw_outputs (N32, N26):
      predictions:
        reference: data/test.jsonl.gz          # gold file IN THE PINNED REPO (.jsonl/.json, .gz or .zip)
        join_field: id                         # unique per example in the reference
        take_fields: [model_answer]            # only these come from the agent; gold comes from `reference`
        drop_fields: []                        # reference fields not passed to the scorer
        match_fields: []                       # rows whose value differs from the reference = other condition, skipped
        expect_len: {}                         # e.g. {model_documents: 20}; list length identifies the condition
        flag_identical: {}                     # e.g. {model_outputs: response}: count copies of stored outputs
        paired_reference_field: null           # e.g. response: also score the authors' outputs on the same examples
        format: jsonl                          # or json (scorer reads one JSON array)

      scoring:                                 # the repo's own scorer, run in a fresh sandbox (no API key)
        command: "python3 scripts/score.py --input {predictions} 2>&1"   # {predictions} only in mode (B)
        parse:
          mode: regex                          # or json: {mode: json, file: out/metrics.json, key: overall.acc}
          pattern: '^accuracy: ([0-9.]+)$'     # must match exactly once (MULTILINE)
          group: 1
          scale: 100                           # optional: scorer prints 0.612, paper prints 61.2

      cost_estimate: {prompt_tokens: 1000000, completion_tokens: 200000}   # optional, per result
```

Rules (enforced by `ssa/evaluator.py:validate_answer_key`):
- No `tolerance` block: the thesis-wide rule is reproduced ≤ 5 %, drifted 5–10 %, failed > 10 % relative.
- No `TBD` anywhere; `paper_value` non-zero; paths relative and inside the repo.
- In mode (B) the command must contain `{predictions}` (replaced by `.ssa_eval/predictions.jsonl`; use `$(dirname {predictions})` for scorers that take a folder).
- The scoring sandbox sees only the pinned repo plus system Python (`/usr`, no project packages). If the scorer needs packages, install pinned versions in a throwaway venv inside the command (see N32).
- Optional `scoring.timeout_s` (seconds, ≤ 4 h) overrides `evaluation.scoring_timeout_s` (900 s) for one key, for scorers that execute generated code (N17: 3,600 s; a full SciCode scoring takes ~3 to 5 min, but the authors allow 1,800 s per step).
- Gold data that is not in the pinned repo (N17: the frozen HF test split and the Google-Drive `test_data.h5`) goes next to the answer keys and into the sandbox via `scoring.extra_files`; record its checksum in the key's header. Large files belong in `.gitignore`.

---

## 3. Verify before any pilot (no API cost)

1. **Tests** (validates every configured key, incl. `paper_id == <ID>`):
   `~/venvs/ssa/bin/python -m pytest -q`
2. **Offline key check** with synthetic outputs through the real scorer in bwrap: copy `scripts/check_n32_key.py` (index scope) or `scripts/check_n26_key.py` (id pool, reference outputs) to `scripts/check_<id>_key.py`, adapt the fake outputs, and require `KEY CHECK PASSED`. It must show that tampered gold in the agent's file is ignored and that the recomputed value equals a value you compute independently.
3. **Zero-cost start**: `echo no | ~/venvs/ssa/bin/python scripts/run_agent.py --target <ID> --pilot` → `status: not_started`, workspace built at the pinned commit with `paper/paper.txt`; delete the run folder and workspace afterwards.

## 4. Pilot, then counted runs

- First pilot at the smallest useful scope (e.g. 1 %): `run_agent.py --target <ID> --pilot`, choose model → result → percent; answer **yes** to long commands for API-bound generation.
- Check in `run_summary.json`: `target_condition`, `scope`, serving route reached the agent, verdict status is a real status (not `no_answer_key` / `missing_outputs` / `not_scorable`), `coverage`, `condition_check`, cost vs estimate.
- Record the pilot, decisions and RQ4 items in `docs/handover_report.md` (§6, §7, §8).
- Counted runs only on the frozen tag, same scope for SA and MAS.
