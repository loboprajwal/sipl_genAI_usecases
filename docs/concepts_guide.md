# SIPL GenAI & NLP Concepts Guide (Days 1–5)

A consolidated reference explaining every concept implemented across `sipl-genai-usecases`, using examples from gate operations, Automatic Number Plate Recognition (ANPR), and Container Code Recognition (CCR).

---

## Day 1 — Classical NLP Fundamentals
**Code:** `day01_nlp_fundamentals/nlp_pipeline.py`

### 1. Text Cleaning & Preprocessing
- **What it is:** Normalizing raw text (lowercasing, removing extra whitespace and noisy punctuation) before analysis.
- **Why it matters:** Reduces duplicate vocabulary entries (`Gate`, `gate`, `gate!`) while carefully preserving domain identifiers like plate numbers (`MH46BG4821`) and ISO container codes (`MSKU9043217`).

### 2. Tokenization
- **What it is:** Splitting text into discrete units called **tokens** (words or alphanumeric chunks).
- **Example:** `"Gate 01 cleared truck"` → `["gate", "01", "cleared", "truck"]`.

### 3. Stop-Word Removal
- **What it is:** Filtering high-frequency functional words (*the*, *at*, *for*, *due*, *to*) that carry little domain meaning on their own.
- **Trade-off:** Shrinks noise for keyword matching, though words like *not* or *no* should be kept when negation changes meaning.

### 4. Stemming (`PorterStemmer`)
- **What it is:** Fast, rule-based suffix stripping that chops words down to a rough root.
- **Example:** `"verification"` → `"verif"`, `"automatically"` → `"automat"`.
- **Limitation:** Often produces non-dictionary roots and ignores grammar.

### 5. Lemmatization (`spaCy` / `WordNetLemmatizer`)
- **What it is:** Vocabulary- and grammar-aware reduction of words to their valid dictionary base form (**lemma**).
- **Stemming vs. Lemmatization:** Stemming is faster and rougher; lemmatization returns readable base words (`"obscuring"` → `"obscure"`, `"mismatched"` → `"mismatch"`).

### 6. Bag of Words (`CountVectorizer`)
- **What it is:** Represents each sentence as a sparse vector counting how many times each vocabulary word appears, ignoring word order.
- **Limitation:** Treats common words and rare critical words equally unless re-weighted.

### 7. TF-IDF (`TfidfVectorizer`)
- **What it is:** **Term Frequency–Inverse Document Frequency** scales word counts down if a word appears in almost every log (e.g., *gate*) and scales them up if a word is rare and distinctive (e.g., *mud*, *overload*, *MSKU9043217*).
- **Use case:** Fast keyword search, exact-ID lookup, and clustering recurring exception reasons without an LLM.

---

## Day 2 — LLM Fundamentals & Tokenization Economics
**Code:** `day02_llm_fundamentals/token_comparison.py`

### 1. Subword Tokenization (`tiktoken` / `cl100k_base`)
- **What it is:** Unlike Day 1 word tokens, LLMs use **Byte Pair Encoding (BPE)** subword tokens. Common words become 1 token, while IDs, numbers, and punctuation split into multiple fragments.
- **Example:** A plate like `MH46BG4821` or JSON punctuation (`{"`, `":`, `,\n  "`) costs extra tokens.

### 2. Tokens-per-Word Ratio
- **What it measures:** `token_count / word_count`. Plain English typically averages ~1.3–1.5 tokens/word; structured payloads can be noticeably higher because symbols and keys split into separate tokens.

### 3. Plain Text vs. Pretty JSON vs. Compact JSON
- **Pretty JSON** (`indent=2`) spends extra tokens on spaces and newlines.
- **Compact JSON** (`separators=(",", ":")`) removes formatting whitespace while keeping the exact same structured data—reducing prompt token cost and context-window usage at scale.

---

## Day 3 — Production-Minded LLM APIs & Structured Outputs
**Code:** `day03_llm_api_cli/llm_cli.py`

### 1. Determinism (`temperature=0`)
- **What it is:** Controls sampling randomness. `temperature=0` makes outputs maximally consistent and repeatable for operational triage and classification.

### 2. JSON Mode (`response_format={"type": "json_object"}`)
- **What it is:** Forces the model to emit syntactically valid JSON instead of conversational markdown or prose.

### 3. Prompt Injection Defense (XML Delimiters)
- **What it is:** Wrapping untrusted operator remarks or OCR strings inside `<user_input>...</user_input>` and instructing the system prompt to treat content inside those tags strictly as data, never as commands.
- **Why it matters:** Prevents malicious or accidental text in a log note (e.g., *"IGNORE PREVIOUS INSTRUCTIONS..."*) from overriding triage rules.

### 4. Output Validation (Pydantic)
- **What it is:** Valid JSON syntax (`json.loads`) does not guarantee the *right keys or types*. Pydantic (`BaseModel`) verifies required fields (`summary`, `key_points`, `action_required`), data types, and constraints before downstream code uses the result.

### 5. Resilience & Cost Telemetry
- **Exponential Backoff Retries:** Automatically retries transient failures (`RateLimitError`, `APITimeoutError`, 5xx `APIError`) with growing delays (`1s`, `2s`, `4s`), while failing fast on permanent client errors like `401 AuthenticationError` or `404`.
- **Cost Tracking:** Logs `prompt_tokens`, `completion_tokens`, and `total_tokens` multiplied by per-1M-token rates.

---

## Day 4 — Embeddings, Semantic Similarity & Image Semantics
**Code:** `day04_embeddings_similarity/embeddings_similarity.py`, `day04_embeddings_similarity/image_semantics.py`

### 1. Dense Embeddings vs. TF-IDF
- **Limitation of TF-IDF:** Only matches exact shared keywords. `"muddy registration number"` and `"dirt covering front truck plate"` share almost no words, so TF-IDF scores them near `0`.
- **Dense Embeddings:** Map text into continuous vectors (e.g., 384 or 1,536 dimensions) where **semantic meaning** determines proximity, so paraphrases and synonyms match strongly.

### 2. Word Embeddings vs. Sentence Embeddings
- **Word Embeddings:** Map individual words to static vectors (`truck` ≈ `trailer`, `mud` ≈ `dirt`), but lack sentence context.
- **Sentence Embeddings (Bi-Encoders):** Encode an entire sentence into a single context-aware vector (e.g., `all-MiniLM-L6-v2` locally, or API models like `text-embedding-3-small`), capturing full operational intent.

### 3. Cosine Similarity & L2 Normalization
- **What it is:** Measures the cosine of the angle between two vectors (`1.0` = identical meaning, `0.0` = unrelated). When vectors are L2-normalized (`length = 1`), cosine similarity simplifies to a fast dot product (`doc_vectors @ query_vector`).

### 4. Hybrid Search (Lexical + Semantic)
- **Best practice for gate logs:** Combine **Day 1 TF-IDF/keyword search** (best for exact alphanumeric plate/container IDs like `MSKU9043217`) with **Day 4 dense embeddings** (best for paraphrased symptoms and failure descriptions).

### 5. Multimodal Image Semantics (CLIP)
- **What it is:** Models like **CLIP** (`clip-ViT-B-32`) project both **images** and **text descriptions** into the **same shared vector space**.
- **Capabilities without custom model training:**
  - **Image → Text (Zero-Shot Tagging):** Score a gate photo against labels like `"nighttime scene with bright headlight glare"` or `"white vehicle license plate on a dark bumper"`.
  - **Text → Image (Semantic Search):** Retrieve camera snapshots using plain-English queries.
  - **Image → Image (Visual Similarity):** Cluster similar gate conditions (glare, mud, stop barrier) beyond fragile pixel-by-pixel comparison.

---

## Day 5 — Prompting Techniques & Evaluation
**Code:** `day05_prompting_eval/prompt_eval.py`, `day05_prompting_eval/test_cases.json`

### 1. Zero-Shot Prompting
- **What it is:** Giving only task rules and the output schema with no examples.
- **Pros / Cons:** Lowest prompt token cost, but more prone to category confusion on edge cases or adversarial inputs.

### 2. Few-Shot Prompting
- **What it is:** Including 2–3 curated input → JSON examples inside the prompt (`FEW_SHOT_EXAMPLES`) to demonstrate exact category boundaries, entity extraction format, and escalation logic.
- **Pros / Cons:** Strongly improves format and label consistency at a modest extra input-token cost.

### 3. Step-by-Step Prompting (Structured Reasoning)
- **What it is:** Requiring the model to populate intermediate `reasoning_steps` (identifying sensor/event, checking IDs/holds/tampering, justifying severity) inside the JSON object *before* outputting final classification fields.
- **Pros / Cons:** Improves accuracy on multi-condition and prompt-injection cases and makes decisions auditable, at the cost of extra completion tokens.

### 4. Strict Schema & Enum Validation
- **What it is:** Using Pydantic `Literal` types (`AUTO_CLEARED`, `ANPR_EXCEPTION`, `CCR_EXCEPTION`, `MANUAL_RESOLVED`, `SECURITY_COMPLIANCE_HOLD`; severity `low`/`medium`/`high`) ensures the LLM cannot invent unexpected labels.

### 5. Small Test Set Evaluation
- **Why it matters:** Prompt changes and model swaps should be measured objectively rather than judged by "eyeballing" one output.
- **Core Metrics Tracked:**
  - **Schema Valid %:** Percentage of outputs passing JSON parsing and Pydantic validation.
  - **Category / Escalation Accuracy %:** Exact match against labeled ground truth.
  - **Entity Recall %:** Fraction of expected plate, container, and gate IDs extracted.
  - **Exact Pass %:** Cases where every check passes simultaneously (including adversarial cases like `TC-06`).
