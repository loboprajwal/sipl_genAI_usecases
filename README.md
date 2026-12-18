# sipl-genai-usecases

Hands-on GenAI & NLP use-case repository covering foundational text processing, LLM tokenization economics, structured LLM CLI tooling, and SIPL gate-operations domain notes (ANPR & CCR).

## Repository Structure

```text
sipl-genai-usecases/
├── .env.example
├── .gitignore
├── README.md
├── requirements.txt
├── day01_nlp_fundamentals/
│   ├── nlp_pipeline.py
│   └── sample_data.txt
├── day02_llm_fundamentals/
│   └── token_comparison.py
├── day03_llm_api_cli/
│   └── llm_cli.py
└── docs/
    ├── day01_nlp_fundamentals_report.md
    ├── day02_llm_fundamentals_note.md
    ├── day03_llm_api_note.md
    └── product_notes/
        ├── anpr_note.md
        └── ccr_note.md
```

## Setup

1. Create and activate a virtual environment:

   **Windows (PowerShell):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   **macOS / Linux:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

   *(Optional)* Download the spaCy English model for Day 1 lemmatization (falls back to NLTK `WordNetLemmatizer` if unavailable):
   ```bash
   python -m spacy download en_core_web_sm
   ```

3. Configure environment variables:

   **Windows (PowerShell):**
   ```powershell
   Copy-Item .env.example .env
   ```

   **macOS / Linux:**
   ```bash
   cp .env.example .env
   ```

   Edit `.env` and set `OPENAI_API_KEY` (plus `LLM_MODEL` and optional `LLM_BASE_URL`).

## Running the Scripts

### Day 1 — NLP Fundamentals Pipeline
Runs preprocessing, tokenization, stop-word removal, stemming, lemmatization, Bag of Words, and TF-IDF on `day01_nlp_fundamentals/sample_data.txt`:
```bash
python day01_nlp_fundamentals/nlp_pipeline.py
```

### Day 2 — LLM Token Comparison
Compares token counts, word counts, and tokens-per-word ratios between plain English gate-entry prose and structured JSON ANPR/gate logs using `tiktoken` (`cl100k_base`):
```bash
python day02_llm_fundamentals/token_comparison.py
```

### Day 3 — Structured LLM API CLI
Dry-run mode (validates CLI arguments and shows the formatted prompt/schema without calling the API):
```bash
python day03_llm_api_cli/llm_cli.py --dry-run "Truck MH-12-AB-4321 held at Gate 2 due to unreadable rear container code."
```

Live API call (requires valid `OPENAI_API_KEY` in `.env` or environment):
```bash
python day03_llm_api_cli/llm_cli.py "Truck MH-12-AB-4321 held at Gate 2 due to unreadable rear container code."
```
