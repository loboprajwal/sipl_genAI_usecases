"""Day 02 — LLM Tokenization Comparison with tiktoken (cl100k_base).

Compares token count, word count, and tokens-per-word ratio between a plain
English gate-entry sentence and a structured JSON gate/ANPR log payload.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import tiktoken

ENCODING_NAME = "cl100k_base"

PLAIN_GATE_SENTENCE = (
    "Truck MH46BG4821 entered Gate 01 Lane 2 at 08:14 IST carrying container "
    "MSKU9043217 with 96.4% ANPR confidence and cleared automated barrier checks."
)

STRUCTURED_GATE_PAYLOAD = {
    "event_id": "GATE-20261218-081422-001",
    "timestamp_ist": "2026-12-18T08:14:22+05:30",
    "gate_id": "GATE-01",
    "lane": 2,
    "direction": "IN",
    "anpr": {
        "plate_number": "MH46BG4821",
        "confidence": 0.964,
        "camera_id": "CAM-G01-L2-FRONT",
    },
    "ccr": {
        "container_number": "MSKU9043217",
        "iso_type": "45G1",
        "manual_review": False,
    },
    "barrier_action": "AUTO_CLEARED",
}


@dataclass(frozen=True)
class TokenMetrics:
    """Summary metrics for a text sample."""

    label: str
    char_count: int
    word_count: int
    token_count: int
    tokens_per_word: float
    sample_tokens: list[str]


def analyze_text(label: str, text: str, encoding: tiktoken.Encoding) -> TokenMetrics:
    """Compute word count, token count, and tokens-per-word ratio."""
    words = text.split()
    token_ids = encoding.encode(text)
    word_count = len(words)
    token_count = len(token_ids)
    ratio = token_count / word_count if word_count else 0.0
    sample_tokens = [encoding.decode([tid]) for tid in token_ids[:12]]

    return TokenMetrics(
        label=label,
        char_count=len(text),
        word_count=word_count,
        token_count=token_count,
        tokens_per_word=ratio,
        sample_tokens=sample_tokens,
    )


def print_metrics(metrics: TokenMetrics) -> None:
    """Print metrics for a single text sample."""
    print(f"\n--- {metrics.label} ---")
    print(f"Characters      : {metrics.char_count}")
    print(f"Word count      : {metrics.word_count}")
    print(f"Token count     : {metrics.token_count}")
    print(f"Tokens / word   : {metrics.tokens_per_word:.2f}")
    print(f"First 12 tokens : {metrics.sample_tokens}")


def main() -> None:
    """Run token comparison on plain text vs. structured JSON payloads."""
    encoding = tiktoken.get_encoding(ENCODING_NAME)

    pretty_json = json.dumps(STRUCTURED_GATE_PAYLOAD, indent=2)
    compact_json = json.dumps(STRUCTURED_GATE_PAYLOAD, separators=(",", ":"))

    samples = [
        ("Plain English Gate-Entry Sentence", PLAIN_GATE_SENTENCE),
        ("Structured JSON Gate/ANPR Payload (Pretty)", pretty_json),
        ("Structured JSON Gate/ANPR Payload (Compact)", compact_json),
    ]

    results = [analyze_text(label, text, encoding) for label, text in samples]

    print(f"Tokenizer encoding: {ENCODING_NAME}")
    for item in results:
        print_metrics(item)

    plain, pretty, compact = results
    print("\n=== Summary Comparison ===")
    print(f"{'Format':<44} {'Words':>7} {'Tokens':>8} {'Tok/Word':>10}")
    print("-" * 73)
    for item in results:
        print(
            f"{item.label:<44} {item.word_count:>7} "
            f"{item.token_count:>8} {item.tokens_per_word:>10.2f}"
        )

    overhead_pretty = pretty.token_count - plain.token_count
    overhead_compact = compact.token_count - plain.token_count
    print(
        f"\nObservation: Pretty JSON uses {overhead_pretty:+d} tokens vs. plain English; "
        f"compact JSON saves {pretty.token_count - compact.token_count} whitespace tokens "
        f"({overhead_compact:+d} vs. plain English)."
    )


if __name__ == "__main__":
    main()
