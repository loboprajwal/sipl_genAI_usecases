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
├── day04_embeddings_similarity/
│   ├── embeddings_similarity.py
│   ├── gate_logs.txt
│   └── image_semantics.py
├── day05_prompting_eval/
│   ├── prompt_eval.py
│   └── test_cases.json
└── docs/
    ├── concepts_guide.md
    ├── day01_nlp_fundamentals_report.md
    ├── day02_llm_fundamentals_note.md
    ├── day03_llm_api_note.md
    ├── day04_embeddings_similarity_note.md
    ├── day05_prompting_eval_note.md
    ├── usecase_architecture_flow.md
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

### Day 4 — Embeddings & Semantic Similarity Search
Local embeddings (`sentence-transformers`, `all-MiniLM-L6-v2`):
```bash
python day04_embeddings_similarity/embeddings_similarity.py
```

Custom query or OpenAI-compatible API embeddings (`--provider api`):
```bash
python day04_embeddings_similarity/embeddings_similarity.py --query "headlight glare obscured license number" --top-k 3
python day04_embeddings_similarity/embeddings_similarity.py --provider api --query "container check digit unreadable"
```

Multimodal image semantics with CLIP (image-to-text tagging, text-to-image search, image-to-image similarity):
```bash
python day04_embeddings_similarity/image_semantics.py
python day04_embeddings_similarity/image_semantics.py --image-dir path/to/gate_photos --query "nighttime headlight glare"
```

### Day 5 — Prompting Techniques & Evaluation
Offline pipeline/validation check (`--dry-run`, no API credits spent):
```bash
python day05_prompting_eval/prompt_eval.py --dry-run
```

Live evaluation comparing `zero_shot`, `few_shot`, and `step_by_step` on `test_cases.json`:
```bash
python day05_prompting_eval/prompt_eval.py --strategy all
python day05_prompting_eval/prompt_eval.py --strategy step_by_step
```
