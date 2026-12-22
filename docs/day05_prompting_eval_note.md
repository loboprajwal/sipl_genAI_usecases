# Day 05 — Prompting Techniques & Evaluation Note

## 1. Title and details
- **Title:** Few-Shot, Step-by-Step Prompting, Output Validation, and Small Test Set Evaluation
- **Module / Script:** `day05_prompting_eval/prompt_eval.py`
- **Test Dataset:** `day05_prompting_eval/test_cases.json`
- **Date:** <!-- YYYY-MM-DD -->
- **Author:** <!-- Name -->

## 2. Objective
Systematically compare `zero_shot`, `few_shot`, and `step_by_step` prompting strategies on a labeled ANPR/CCR/gate-operations test set using Pydantic schema validation and objective accuracy metrics.

## 3. Concepts
- **Zero-Shot Prompting:** Supplies only task rules and schema without examples; fast and token-cheap, but more sensitive to ambiguous boundaries or embedded prompt injection.
- **Few-Shot Prompting:** Includes 2–3 curated input/output pairs (`FEW_SHOT_EXAMPLES`) that anchor category definitions, entity formatting, and escalation behavior.
- **Step-by-Step Prompting (Structured Reasoning):** Requires intermediate `reasoning_steps` inside the JSON output before committing `category`, `severity`, and `escalation_required`, improving auditability and edge-case accuracy while preserving `json_object` parsing.
- **Output Validation (Pydantic):** `GateTriageOutput` validates allowed enum literals (`category`, `severity`), types, and non-empty `reasoning_steps` (when required), catching malformed outputs before downstream automation.
- **Evaluation Harness:** Measures `Schema Valid %`, `Category Acc %`, `Escalation Acc %`, `Entity Recall %`, and `Exact Pass %` across `test_cases.json`.

## 4. Method
1. Define 6 labeled gate-triage test cases in `day05_prompting_eval/test_cases.json`, covering clear releases, ANPR mud holds, CCR check-digit errors, compliance overloads, manual resolutions, and an adversarial prompt-injection case (`TC-06`).
2. Build `build_messages()` to switch cleanly between `zero_shot`, `few_shot`, and `step_by_step` while wrapping untrusted log notes in `<user_input>` XML delimiters.
3. Validate model JSON responses with `GateTriageOutput.model_validate(...)` and score each prediction against ground truth (`evaluate_prediction`).
4. Run `--dry-run` first to verify scoring/validation logic offline, then run live comparisons across strategies.

## 5. Observations / Application Notes
- <!-- Record live accuracy and token cost differences across zero_shot, few_shot, and step_by_step -->
- **Cost vs. Accuracy Trade-off:** `few_shot` and `step_by_step` consume more prompt/completion tokens than `zero_shot`; run a small test set first to confirm whether the accuracy gain justifies the extra tokens.
- **Regression Safety:** Keep `test_cases.json` versioned whenever updating `SYSTEM_PROMPT` or switching `LLM_MODEL` so prompt regressions are caught before deployment.
