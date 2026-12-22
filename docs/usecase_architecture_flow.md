# SIPL GenAI Use-Case Architecture Flow

## 1. Title and details
- **Title:** End-to-End Architecture Flow for Gate Operations (ANPR & CCR) GenAI Pipeline
- **Scope:** Connects Day 01–Day 05 modules (`day01_nlp_fundamentals`, `day02_llm_fundamentals`, `day03_llm_api_cli`, `day04_embeddings_similarity`, `day05_prompting_eval`)
- **Domain:** Automated Number Plate Recognition (ANPR), Container Code Recognition (CCR), and Gate Exception Triage

## 2. Objective
Provide a unified architectural view showing how raw gate events—camera snapshots, OCR outputs, and free-text operator notes—flow through classical NLP normalization, multimodal semantic retrieval, token-efficient payload shaping, and resilient structured LLM summarization.

## 3. End-to-End Architecture Flow

```mermaid
flowchart TD
    A["Gate Sensors & Cameras (ANPR, CCR, Weighbridge, Operator Notes)"] --> B["Raw Event Payload (JSON Logs + Snapshot Images)"]

    subgraph D1["Day 1: Classical NLP Preprocessing"]
        B --> C1["Clean & Tokenize Text (nlp_pipeline.py)"]
        C1 --> C2["Preserve IDs & Lemmatize (Plate / ISO Codes)"]
        C2 --> C3["Lexical Index (CountVectorizer / TF-IDF)"]
    end

    subgraph D4["Day 4: Multimodal Semantic Layer"]
        B --> E1["Text Embeddings (embeddings_similarity.py)"]
        B --> E2["Image Embeddings via CLIP (image_semantics.py)"]
        E1 --> E3["Semantic Incident Search (Top-k Past Logs)"]
        E2 --> E4["Zero-Shot Scene Tags (Glare / Mud / Barrier)"]
    end

    C3 --> F["Hybrid Retrieval Context (Exact IDs + Semantic Matches + Scene Tags)"]
    E3 --> F
    E4 --> F

    subgraph D2["Day 2: Token & Cost Optimization"]
        F --> G1["Shape Compact JSON Payload (token_comparison.py)"]
        G1 --> G2["Token Budget Check (tiktoken cl100k_base)"]
    end

    subgraph D3["Day 3 & Day 5: Structured LLM, Prompting & Eval"]
        G2 --> H1["Select Strategy: Few-Shot / Step-by-Step + XML Tags (llm_cli.py / prompt_eval.py)"]
        H1 --> H2["LLM Call (temperature=0, json_object, Exponential Backoff)"]
        H2 --> H3["Pydantic Validation (GateNoteResponse / GateTriageOutput)"]
        H3 --> H4["Usage, Cost & Test-Set Accuracy Metrics (test_cases.json)"]
    end

    H3 --> I["Gate Operator UI / Supervisor Escalation / TOS Update"]
```

## 4. Runtime Exception-Triage Sequence

```mermaid
sequenceDiagram
    participant Gate as "ANPR / CCR Gate Lane"
    participant NLP as "Day 1 + Day 4 Retrieval"
    participant Budget as "Day 2 Token Control"
    participant LLM as "Day 3 LLM CLI"
    participant Ops as "Gate Operator / TOS"

    Gate->>NLP: Emit exception text + camera snapshot
    NLP->>NLP: Clean text, check TF-IDF exact IDs, embed query & image
    NLP-->>Budget: Top-k historical incidents + zero-shot image tag
    Budget->>Budget: Compact JSON & verify cl100k_base token count
    Budget-->>LLM: Prompt payload wrapped in XML delimiters
    LLM->>LLM: Call API (max 3 retries), parse JSON, validate GateNoteResponse
    LLM-->>Ops: Structured JSON (summary, key_points, action_required) + cost
```

## 5. Component Mapping & Observations

| Stage | Module / File | Role in Architecture |
| :--- | :--- | :--- |
| **1. Text Normalization & Lexical Baseline** | `day01_nlp_fundamentals/nlp_pipeline.py` | Cleans operator/OCR logs, preserves plate & ISO IDs, builds BoW & TF-IDF baselines for exact-term matching. |
| **2. Payload & Token Economics** | `day02_llm_fundamentals/token_comparison.py` | Measures `cl100k_base` tokens/word across plain text vs. pretty/compact JSON to keep context size and spend low. |
| **3. Text Semantic Search** | `day04_embeddings_similarity/embeddings_similarity.py` | Retrieves paraphrased historical gate incidents (e.g., *registration number* ↔ *truck plate*, *dirt* ↔ *mud*) using dense cosine similarity. |
| **4. Image Semantics (Multimodal)** | `day04_embeddings_similarity/image_semantics.py` | Uses CLIP (`clip-ViT-B-32`) to tag gate snapshots zero-shot (glare, mud, stop barrier) and support text-to-image / image-to-image retrieval. |
| **5. Structured LLM Triage CLI** | `day03_llm_api_cli/llm_cli.py` | Enforces `<user_input>` prompt isolation, retries transient API errors with backoff, validates `GateNoteResponse` with Pydantic, and logs token cost. |
| **6. Prompting & Evaluation Harness** | `day05_prompting_eval/prompt_eval.py`, `day05_prompting_eval/test_cases.json` | Benchmarks `zero_shot`, `few_shot`, and `step_by_step` prompting against labeled ANPR/CCR/security test cases with Pydantic validation. |
| **7. Domain Specifications** | `docs/product_notes/anpr_note.md`, `docs/product_notes/ccr_note.md` | Captures field-level ANPR/CCR read targets, events, manual-review triggers, and operational pain points. |

### Key Design Principles
- **Hybrid Retrieval before LLM:** Exact identifiers (plate numbers, ISO container codes) are matched lexically (Day 1), while symptoms and camera conditions are matched semantically across text and images (Day 4).
- **Prompt & Cost Hygiene:** Context payloads are compacted and token-checked (Day 2) before wrapping untrusted inputs in XML tags and enforcing strict Pydantic schemas (Day 3).
- **Graceful Fallbacks:** Offline/local models (`WordNetLemmatizer`, `all-MiniLM-L6-v2`, `clip-ViT-B-32`) and `--dry-run` modes allow testing every stage without mandatory API spend.
