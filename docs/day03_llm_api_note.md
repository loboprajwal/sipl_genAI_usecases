# Day 03 — LLM API & Structured CLI Note

## 1. Title and details
- **Title:** Resilient Structured-Output LLM CLI for Gate Notes
- **Module / Script:** `day03_llm_api_cli/llm_cli.py`
- **Date:** <!-- YYYY-MM-DD -->
- **Author:** <!-- Name -->

## 2. Objective
Build a production-minded CLI tool that sends gate/ANPR/CCR notes to an OpenAI-compatible chat completion API, enforces deterministic structured JSON validated by Pydantic, handles transient errors with exponential backoff, and tracks token usage and cost.

## 3. Concepts
- **Deterministic JSON Mode:** Using `temperature=0` and `response_format={"type": "json_object"}` reduces output variance and guarantees valid JSON syntax from supported models.
- **Prompt Injection Defense (XML Delimiters):** Wrapping untrusted log/operator text in `<user_input>...</user_input>` separates system instructions from user data.
- **Schema Validation (Pydantic):** `GateNoteResponse` enforces required keys (`summary`, `key_points`, `action_required`) and non-empty types before downstream consumption.
- **Resilience & Cost Visibility:** Retrying `RateLimitError`, `APITimeoutError`, and `APIError` with exponential backoff prevents transient failures, while reporting token usage and estimated USD cost enables budget monitoring.

## 4. Method
1. Load `OPENAI_API_KEY`, `LLM_MODEL`, and optional `LLM_BASE_URL` via `python-dotenv` (exiting cleanly if required values are missing in live mode).
2. Parse CLI arguments via `argparse`, including `--dry-run` for zero-cost verification.
3. Wrap the input note in `<user_input>` tags and call `chat.completions.create(...)` with up to 3 retries and exponential backoff.
4. Parse JSON (`json.JSONDecodeError` handling) and validate against `GateNoteResponse`.
5. Print validated JSON output alongside `prompt_tokens`, `completion_tokens`, `total_tokens`, and estimated cost.

## 5. Observations / Application Notes
- <!-- Record observations from --dry-run and live test runs -->
- **Dry-run testing:** `--dry-run` verifies argument parsing, XML prompt wrapping, and Pydantic schema serialization without spending API credits.
- **Model portability:** Setting `LLM_BASE_URL` allows pointing the same CLI at local or enterprise OpenAI-compatible gateways.
