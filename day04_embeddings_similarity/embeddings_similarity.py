"""Day 04 — Embeddings and Semantic Similarity Search on Gate / ANPR / CCR Logs.

Demonstrates:
1. Word embeddings & pairwise word similarity
2. Sentence embeddings for gate/ANPR/CCR incident logs
3. Semantic similarity search (cosine similarity) vs. Day 1 TF-IDF lexical search

Supports two embedding backends:
- local (default): sentence-transformers ('all-MiniLM-L6-v2')
- api: OpenAI-compatible embeddings endpoint via .env (OPENAI_API_KEY, LLM_BASE_URL, EMBEDDING_MODEL)
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

GATE_LOGS_PATH = Path(__file__).resolve().parent / "gate_logs.txt"
DEFAULT_LOCAL_MODEL = "all-MiniLM-L6-v2"
DEFAULT_API_MODEL = "text-embedding-3-small"
DEFAULT_QUERY = "muddy registration number could not be read at entry lane"

WORD_PAIRS = [
    ("truck", "trailer"),
    ("truck", "container"),
    ("container", "cargo"),
    ("barrier", "gate"),
    ("mud", "dirt"),
    ("truck", "invoice"),
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Explore word/sentence embeddings and semantic search on gate logs."
    )
    parser.add_argument(
        "--provider",
        choices=("local", "api"),
        default="local",
        help="Embedding backend: 'local' (sentence-transformers) or 'api' (OpenAI-compatible).",
    )
    parser.add_argument(
        "--model",
        default="",
        help="Optional model override (defaults to all-MiniLM-L6-v2 or EMBEDDING_MODEL / text-embedding-3-small).",
    )
    parser.add_argument(
        "--query",
        default=DEFAULT_QUERY,
        help="Search query to match against day04_embeddings_similarity/gate_logs.txt.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of top matching gate logs to return (default: 3).",
    )
    return parser.parse_args(argv)


def load_logs(path: Path) -> list[str]:
    """Load non-empty gate log sentences from disk."""
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize rows so cosine similarity equals dot product."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return vectors / norms


class LocalEmbedder:
    """Local sentence-transformers embedding wrapper."""

    def __init__(self, model_name: str) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is not installed. Run: pip install -r requirements.txt"
            ) from exc

        try:
            self.model = SentenceTransformer(model_name)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load local embedding model '{model_name}': {exc}\n"
                "If offline without a cached model, connect once to download it or pass --provider api."
            ) from exc
        self.model_name = model_name

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = self.model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        return np.asarray(vectors, dtype=np.float32)


class ApiEmbedder:
    """OpenAI-compatible embeddings API wrapper."""

    def __init__(self, model_name: str) -> None:
        load_dotenv()
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        base_url = os.getenv("LLM_BASE_URL", "").strip() or None
        if not api_key or api_key == "your_key_here":
            raise RuntimeError(
                "OPENAI_API_KEY is missing or unset in .env. Set a valid key or use --provider local."
            )

        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "openai package is not installed. Run: pip install -r requirements.txt"
            ) from exc

        kwargs = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        self.client = OpenAI(**kwargs)
        self.model_name = model_name

    def embed(self, texts: list[str]) -> np.ndarray:
        response = self.client.embeddings.create(model=self.model_name, input=texts)
        vectors = np.array([item.embedding for item in response.data], dtype=np.float32)
        return l2_normalize(vectors)


def build_embedder(provider: str, model_override: str) -> LocalEmbedder | ApiEmbedder:
    """Instantiate the requested embedding backend."""
    if provider == "local":
        return LocalEmbedder(model_override or DEFAULT_LOCAL_MODEL)

    load_dotenv()
    api_model = model_override or os.getenv("EMBEDDING_MODEL", "").strip() or DEFAULT_API_MODEL
    return ApiEmbedder(api_model)


def print_section(title: str) -> None:
    """Print formatted section header."""
    print(f"\n{'=' * 72}")
    print(title)
    print("=" * 72)


def run_word_similarity_demo(embedder: LocalEmbedder | ApiEmbedder) -> None:
    """Compute and display cosine similarity for related vs. unrelated word pairs."""
    unique_words = sorted({word for pair in WORD_PAIRS for word in pair})
    word_vectors = embedder.embed(unique_words)
    vector_map = {word: vec for word, vec in zip(unique_words, word_vectors)}

    print_section(f"1. Word Embeddings & Cosine Similarity (dim={word_vectors.shape[1]})")
    for w1, w2 in WORD_PAIRS:
        score = float(np.dot(vector_map[w1], vector_map[w2]))
        print(f"sim({w1:<10}, {w2:<10}) = {score:.4f}")


def run_sentence_search_demo(
    embedder: LocalEmbedder | ApiEmbedder,
    logs: list[str],
    query: str,
    top_k: int,
) -> None:
    """Compare TF-IDF lexical search against dense semantic similarity search."""
    print_section("2. Sentence Embeddings & Semantic Search vs. TF-IDF")
    print(f"Query: \"{query}\"")
    print(f"Corpus size: {len(logs)} gate/ANPR/CCR log entries\n")

    # Lexical baseline (Day 1 TF-IDF)
    tfidf = TfidfVectorizer(stop_words="english")
    tfidf_docs = tfidf.fit_transform(logs)
    tfidf_query = tfidf.transform([query])
    tfidf_scores = cosine_similarity(tfidf_query, tfidf_docs).ravel()
    tfidf_top_idx = np.argsort(tfidf_scores)[::-1][:top_k]

    print(f"--- Top-{top_k} Lexical Matches (TF-IDF) ---")
    for rank, idx in enumerate(tfidf_top_idx, start=1):
        print(f"{rank}. [score={tfidf_scores[idx]:.4f}] {logs[idx]}")

    # Semantic similarity search (Day 4 Dense Embeddings)
    doc_vectors = embedder.embed(logs)
    query_vector = embedder.embed([query])[0]
    semantic_scores = doc_vectors @ query_vector
    semantic_top_idx = np.argsort(semantic_scores)[::-1][:top_k]

    print(f"\n--- Top-{top_k} Semantic Matches ({embedder.model_name}) ---")
    for rank, idx in enumerate(semantic_top_idx, start=1):
        print(f"{rank}. [score={semantic_scores[idx]:.4f}] {logs[idx]}")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    if args.top_k < 1:
        print("Error: --top-k must be at least 1.", file=sys.stderr)
        return 1

    logs = load_logs(GATE_LOGS_PATH)
    top_k = min(args.top_k, len(logs))

    try:
        embedder = build_embedder(args.provider, args.model)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Provider: {args.provider} | Model: {embedder.model_name}")
    run_word_similarity_demo(embedder)
    run_sentence_search_demo(embedder, logs, args.query, top_k)
    return 0


if __name__ == "__main__":
    sys.exit(main())
