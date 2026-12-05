Task: reproduce one quantitative result of the paper in your workspace.

Before any evaluation or reproduced-model API call, list every model for which the paper reports results, with its source location and reported value, and call `select_target_model`. The user chooses the target; reproduce only that model.

Paper ID (use it in your result file): N26
Paper PDF: /workspace/paper/MMLU-Pro_arXiv2406.01574v6.pdf
Paper text: /workspace/paper/paper.txt (if present; otherwise extract it with pdftotext)
Authors' code: /workspace/repo/

Environment:
- Model access: an OpenRouter API key is in the environment variable OPENROUTER_API_KEY; base URL https://openrouter.ai/api/v1.
- Network access is available for installing packages and downloading files.

Limits: at most 120 steps and about 300 minutes. Plan so you finish in time.

Deliverables:
1. Identify the selected result (table or figure, condition, metric). Explain the choice briefly in your final message.
2. Run the authors' scoring or evaluation on outputs you produced, and record the number.
3. Write /workspace/.ssa/result.json with exactly these fields:
{
  "schema_version": "1",
  "paper_id": "N26",
  "target": {"metric": "...", "paper_value": <number printed in the paper>, "condition": "...", "table_ref": "..."},
  "reproduced": {"metric": "...", "value": <number you measured>, "command": "...", "output_file": "..."},
  "raw_outputs": ["<paths relative to /workspace/repo>"],
  "scoring_command": "<command that produced the value, run from /workspace/repo>"
}
4. End with a short final message and no tool calls.
