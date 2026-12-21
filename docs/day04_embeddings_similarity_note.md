# Day 04 — Embeddings & Semantic Similarity Note

## 1. Title and details
- **Title:** Word Embeddings, Sentence Embeddings, and Multimodal Image Semantics on Gate Logs
- **Module / Script:** `day04_embeddings_similarity/embeddings_similarity.py`, `day04_embeddings_similarity/image_semantics.py`
- **Sample Corpus:** `day04_embeddings_similarity/gate_logs.txt`
- **Date:** <!-- YYYY-MM-DD -->
- **Author:** <!-- Name -->

## 2. Objective
Demonstrate how dense word and sentence embeddings capture semantic meaning beyond exact keyword overlap, and compare dense cosine similarity search against Day 1 TF-IDF lexical matching over ANPR/CCR gate logs.

## 3. Concepts
- **Dense Embeddings:** Fixed-length numeric vector representations (e.g., 384-d for `all-MiniLM-L6-v2` or 1,536-d for `text-embedding-3-small`) learned so semantically related text lies close together in vector space.
- **Word vs. Sentence Embeddings:** Word-level vectors measure lexical similarity (e.g., `truck` vs. `trailer`), whereas sentence-level bi-encoders encode full context, paraphrases, and operational intent.
- **Cosine Similarity Search:** Measures angle similarity between an L2-normalized query vector and document vectors (`doc_vectors @ query_vector`) to rank top-$k$ matches.
- **Lexical (TF-IDF) vs. Semantic Search:** TF-IDF requires overlapping words; embeddings match conceptually similar descriptions (e.g., *"muddy registration number"* matching *"heavy mud covering the front bumper"* on ANPR plate failure).
- **Multimodal Image Embeddings (CLIP):** Vision-language models (`clip-ViT-B-32`) map both images and text into a **shared** vector space, enabling zero-shot scene tagging (image → text), natural-language photo retrieval (text → image), and visual similarity (image → image) without pixel-by-pixel matching.

## 4. Method
1. Load gate/ANPR/CCR incident sentences from `day04_embeddings_similarity/gate_logs.txt`.
2. Initialize either the local `sentence-transformers` backend (`all-MiniLM-L6-v2`) or the OpenAI-compatible `--provider api` backend (`EMBEDDING_MODEL`).
3. Embed domain word pairs (`truck`/`trailer`, `mud`/`dirt`, `barrier`/`gate`, `truck`/`invoice`) and print cosine similarity scores.
4. Embed the log corpus and user query, then print top-$k$ results from TF-IDF side-by-side with top-$k$ results from dense semantic search.
5. Run `image_semantics.py` with CLIP (`clip-ViT-B-32`) over gate snapshots (`sample_images/` or `--image-dir`) to perform zero-shot scene tagging, text-to-image search, and image-to-image similarity scoring.

## 5. Observations / Application Notes
- <!-- Record similarity scores observed between local vs. API embedding models -->
- **Paraphrase recall:** Semantic search retrieves relevant ANPR/CCR failures even when operators use different phrasing (e.g., *registration number* vs. *truck plate*, *dirt* vs. *mud*).
- **Exact-ID edge case:** Hybrid search (combining TF-IDF/BM25 for exact plate/container IDs like `MSKU9043217` + embeddings for symptom descriptions) is ideal for production gate-incident retrieval.
