# Day 02 — LLM Fundamentals Note

## 1. Title and details
- **Title:** Subword Tokenization & Payload Efficiency (`cl100k_base`)
- **Module / Script:** `day02_llm_fundamentals/token_comparison.py`
- **Date:** <!-- YYYY-MM-DD -->
- **Author:** <!-- Name -->

## 2. Objective
Measure how `tiktoken` (`cl100k_base`) tokenizes plain English gate-entry prose compared to pretty-printed and compact JSON ANPR/CCR log payloads, focusing on token count, word count, and tokens-per-word ratio.

## 3. Concepts
- **Subword Tokenization (BPE / `cl100k_base`):** LLMs process text as subword token IDs rather than whitespace-delimited words; numbers, punctuation, camel/snake keys, and indentation split into extra tokens.
- **Tokens-per-Word Ratio:** Plain English prose typically averages ~1.3–1.5 tokens/word, whereas structured JSON carries structural overhead (braces, quotes, colons, keys, newlines).
- **Context & Cost Impact:** Token counts directly determine prompt latency, context window budget, and API spend across high-volume gate-event streams.

## 4. Method
1. Define an equivalent gate-entry event in plain English and as a structured Python/JSON dictionary.
2. Encode plain English, pretty-printed JSON (`indent=2`), and compact JSON (`separators=(",", ":")`) using `tiktoken.get_encoding("cl100k_base")`.
3. Compute character count, word count, token count, and tokens-per-word ratio for each format.

## 5. Observations / Application Notes
- <!-- Record exact counts printed by token_comparison.py -->
- **JSON structural overhead:** Repeated field names, quotes, and indentation increase total tokens even when conveying the same operational facts.
- **Batch prompt optimization:** Stripping pretty-print indentation (compact JSON) or flattening only relevant fields reduces input token usage without losing structured semantics.
