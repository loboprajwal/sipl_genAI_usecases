"""Day 01 — NLP Fundamentals Pipeline on Gate / ANPR / CCR Log Sentences.

Demonstrates step-by-step text preprocessing, tokenization, stop-word removal,
stemming (PorterStemmer), lemmatization (spaCy with NLTK WordNetLemmatizer
fallback), Bag of Words (CountVectorizer), and TF-IDF (TfidfVectorizer).
"""

from __future__ import annotations

import re
from pathlib import Path

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import RegexpTokenizer, word_tokenize
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

SAMPLE_DATA_PATH = Path(__file__).resolve().parent / "sample_data.txt"

FALLBACK_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "has", "he", "in", "is", "it", "its", "of", "on", "that", "the",
    "to", "was", "were", "while", "will", "with",
}


def ensure_nltk_resource(resource_path: str, download_name: str) -> bool:
    """Check for an NLTK resource and download it quietly if missing."""
    try:
        nltk.data.find(resource_path)
        return True
    except LookupError:
        try:
            nltk.download(download_name, quiet=True)
            nltk.data.find(resource_path)
            return True
        except Exception:
            return False


def load_sentences(path: Path) -> list[str]:
    """Load non-empty log lines from sample_data.txt."""
    text = path.read_text(encoding="utf-8")
    return [line.strip() for line in text.splitlines() if line.strip()]


def clean_text(text: str) -> str:
    """Lowercase text and strip punctuation/symbols while keeping alphanumerics."""
    lowered = text.lower()
    cleaned = re.sub(r"[^a-z0-9\s]", " ", lowered)
    return re.sub(r"\s+", " ", cleaned).strip()


def tokenize_text(text: str, use_punkt: bool) -> list[str]:
    """Tokenize cleaned text using NLTK word_tokenize or RegexpTokenizer fallback."""
    if use_punkt:
        return word_tokenize(text)
    return RegexpTokenizer(r"[a-z0-9]+").tokenize(text)


def remove_stopwords(tokens: list[str], stop_words: set[str]) -> list[str]:
    """Filter out common stop words from a token list."""
    return [token for token in tokens if token not in stop_words]


def stem_tokens(tokens: list[str], stemmer: PorterStemmer) -> list[str]:
    """Apply NLTK PorterStemmer to each token."""
    return [stemmer.stem(token) for token in tokens]


def lemmatize_tokens(
    tokens: list[str],
    spacy_nlp,
    wordnet_lemmatizer: WordNetLemmatizer | None,
) -> list[str]:
    """Lemmatize tokens using spaCy if loaded, else NLTK WordNetLemmatizer."""
    if spacy_nlp is not None:
        doc = spacy_nlp(" ".join(tokens))
        return [token.lemma_ for token in doc if not token.is_space]
    if wordnet_lemmatizer is not None:
        return [wordnet_lemmatizer.lemmatize(token) for token in tokens]
    return tokens


def load_spacy_model():
    """Try loading spaCy en_core_web_sm; return None with a clear fallback note if absent."""
    try:
        import spacy

        return spacy.load("en_core_web_sm")
    except Exception as exc:
        print(
            "[Note] spaCy model 'en_core_web_sm' is not available "
            f"({type(exc).__name__}). Falling back to NLTK WordNetLemmatizer.\n"
            "       To enable spaCy lemmatization, run: python -m spacy download en_core_web_sm\n"
        )
        return None


def print_section(title: str) -> None:
    """Print a formatted section header."""
    print(f"\n{'=' * 72}")
    print(title)
    print("=" * 72)


def main() -> None:
    """Run the full Day 01 NLP pipeline on sample_data.txt."""
    sentences = load_sentences(SAMPLE_DATA_PATH)
    print(f"Loaded {len(sentences)} gate/ANPR/CCR log sentences from {SAMPLE_DATA_PATH.name}.")

    has_punkt = ensure_nltk_resource("tokenizers/punkt_tab", "punkt_tab") or ensure_nltk_resource(
        "tokenizers/punkt", "punkt"
    )
    has_stopwords = ensure_nltk_resource("corpora/stopwords", "stopwords")
    has_wordnet = ensure_nltk_resource("corpora/wordnet", "wordnet")
    ensure_nltk_resource("corpora/omw-1.4", "omw-1.4")

    stop_words = set(stopwords.words("english")) if has_stopwords else FALLBACK_STOPWORDS
    if not has_stopwords:
        print("[Note] NLTK stopwords corpus unavailable; using built-in fallback stop-word set.")

    spacy_nlp = load_spacy_model()
    wordnet_lemmatizer = WordNetLemmatizer() if (spacy_nlp is None and has_wordnet) else None
    if spacy_nlp is None and not has_wordnet:
        print("[Note] NLTK wordnet corpus unavailable; returning tokens unchanged for lemmatization.")

    stemmer = PorterStemmer()

    # 1. Text cleaning / preprocessing
    print_section("1. Text Cleaning & Preprocessing")
    cleaned_docs = [clean_text(sentence) for sentence in sentences]
    for idx, (raw, cleaned) in enumerate(zip(sentences, cleaned_docs), start=1):
        print(f"[{idx}] Raw    : {raw}")
        print(f"    Cleaned: {cleaned}")

    # 2. Tokenization
    print_section("2. Tokenization")
    tokenized_docs = [tokenize_text(doc, use_punkt=has_punkt) for doc in cleaned_docs]
    for idx, tokens in enumerate(tokenized_docs, start=1):
        print(f"[{idx}] {tokens}")

    # 3. Stop-word removal
    print_section("3. Stop-Word Removal")
    filtered_docs = [remove_stopwords(tokens, stop_words) for tokens in tokenized_docs]
    for idx, tokens in enumerate(filtered_docs, start=1):
        print(f"[{idx}] {tokens}")

    # 4. Stemming (NLTK PorterStemmer)
    print_section("4. Stemming (NLTK PorterStemmer)")
    stemmed_docs = [stem_tokens(tokens, stemmer) for tokens in filtered_docs]
    for idx, tokens in enumerate(stemmed_docs, start=1):
        print(f"[{idx}] {tokens}")

    # 5. Lemmatization
    lemmatizer_label = "spaCy (en_core_web_sm)" if spacy_nlp is not None else "NLTK WordNetLemmatizer"
    print_section(f"5. Lemmatization ({lemmatizer_label})")
    lemmatized_docs = [
        lemmatize_tokens(tokens, spacy_nlp=spacy_nlp, wordnet_lemmatizer=wordnet_lemmatizer)
        for tokens in filtered_docs
    ]
    for idx, tokens in enumerate(lemmatized_docs, start=1):
        print(f"[{idx}] {tokens}")

    normalized_corpus = [" ".join(tokens) for tokens in lemmatized_docs]

    # 6. Bag of Words (CountVectorizer)
    print_section("6. Bag of Words (CountVectorizer)")
    bow_vectorizer = CountVectorizer()
    bow_matrix = bow_vectorizer.fit_transform(normalized_corpus)
    bow_vocab = bow_vectorizer.get_feature_names_out()
    print(f"Vocabulary size: {len(bow_vocab)}")
    print(f"Sample features: {list(bow_vocab[:15])}")
    for idx, row in enumerate(bow_matrix.toarray(), start=1):
        non_zero = {bow_vocab[i]: int(val) for i, val in enumerate(row) if val > 0}
        print(f"[{idx}] {non_zero}")

    # 7. TF-IDF (TfidfVectorizer)
    print_section("7. TF-IDF (TfidfVectorizer)")
    tfidf_vectorizer = TfidfVectorizer()
    tfidf_matrix = tfidf_vectorizer.fit_transform(normalized_corpus)
    tfidf_vocab = tfidf_vectorizer.get_feature_names_out()
    for idx, row in enumerate(tfidf_matrix.toarray(), start=1):
        top_terms = sorted(
            ((tfidf_vocab[i], round(float(val), 4)) for i, val in enumerate(row) if val > 0),
            key=lambda item: item[1],
            reverse=True,
        )[:6]
        print(f"[{idx}] Top TF-IDF terms: {top_terms}")


if __name__ == "__main__":
    main()
