# Day 01 — NLP Fundamentals Report

## 1. Title and details
- **Title:** Classical NLP Pipeline on Gate, ANPR, and CCR Log Text
- **Module / Script:** `day01_nlp_fundamentals/nlp_pipeline.py`
- **Sample Dataset:** `day01_nlp_fundamentals/sample_data.txt`
- **Date:** <!-- YYYY-MM-DD -->
- **Author:** <!-- Name -->

## 2. Objective
Demonstrate core text-normalization and vectorization techniques—cleaning, tokenization, stop-word removal, stemming, lemmatization, Bag of Words (`CountVectorizer`), and TF-IDF (`TfidfVectorizer`)—using realistic gate operations, ANPR, and CCR log sentences.

## 3. Concepts
- **Text Cleaning & Preprocessing:** Lowercasing, punctuation removal, and whitespace normalization to reduce vocabulary sparsity.
- **Tokenization:** Splitting raw sentences into discrete word/alphanumeric tokens.
- **Stop-Word Removal:** Filtering high-frequency functional words (e.g., *at*, *the*, *for*) that carry minimal domain signal.
- **Stemming (`PorterStemmer`):** Rule-based suffix stripping that normalizes morphological variants quickly, sometimes producing non-dictionary roots.
- **Lemmatization (`spaCy` / `WordNetLemmatizer`):** Vocabulary- and grammar-aware normalization back to valid base forms (lemmas).
- **Bag of Words (`CountVectorizer`):** Sparse document-term frequency representation ignoring token order.
- **TF-IDF (`TfidfVectorizer`):** Re-weights term frequency by inverse document frequency so rare domain-specific tokens (plate IDs, container codes, error reasons) stand out over common gate terms.

## 4. Method
1. Load gate/ANPR/CCR sentences from `day01_nlp_fundamentals/sample_data.txt`.
2. Normalize case and strip punctuation while preserving alphanumeric identifiers (plates, ISO codes, gate IDs).
3. Tokenize and filter English stop words.
4. Compare `PorterStemmer` output against `spaCy` (`en_core_web_sm`) or fallback NLTK `WordNetLemmatizer` output.
5. Vectorize the lemmatized corpus using `CountVectorizer` and `TfidfVectorizer` and inspect top-weighted terms per log line.

## 5. Observations / Application Notes
- <!-- Record observations from running nlp_pipeline.py on sample_data.txt -->
- **Identifier preservation:** Stripping punctuation carefully ensures plate numbers (`MH46BG4821`) and container codes (`MSKU9043217`) remain intact as single tokens.
- **Stemming vs. Lemmatization:** Compare where `PorterStemmer` truncates domain terms (e.g., *verification*, *automatically*) versus `WordNetLemmatizer`/`spaCy`.
- **Gate log applicability:** TF-IDF helps surface exception reasons (*mud*, *mismatched*, *detention*) for triage or clustering before involving an LLM.
