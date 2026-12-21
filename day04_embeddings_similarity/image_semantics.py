"""Day 04 — Multimodal Image Semantics with CLIP Embeddings.

Demonstrates how semantic embeddings work for images by mapping both images and
text descriptions into a shared vector space (CLIP via sentence-transformers):
1. Image-to-Text zero-shot semantic tagging (scene classification without training)
2. Text-to-Image semantic search (querying gate snapshots using natural language)
3. Image-to-Image visual similarity (comparing snapshots beyond raw pixel diffing)

By default, loads images from day04_embeddings_similarity/sample_images/
(creating synthetic demo gate-scene PNGs if the folder is empty). Pass
--image-dir to evaluate your own ANPR/CCR camera snapshots.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SAMPLE_IMAGES_DIR = Path(__file__).resolve().parent / "sample_images"
DEFAULT_CLIP_MODEL = "clip-ViT-B-32"
DEFAULT_QUERY = "bright headlight glare at night on gate camera"
SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

CANDIDATE_SCENE_LABELS = [
    "white vehicle license plate on a dark bumper",
    "blue shipping container side panel with white code",
    "nighttime scene with bright headlight glare",
    "red stop barrier sign at a gate lane",
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Demonstrate multimodal image semantics using CLIP embeddings."
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=SAMPLE_IMAGES_DIR,
        help="Directory containing gate/ANPR/CCR images (default: sample_images/).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_CLIP_MODEL,
        help=f"CLIP model name in sentence-transformers (default: {DEFAULT_CLIP_MODEL}).",
    )
    parser.add_argument(
        "--query",
        default=DEFAULT_QUERY,
        help="Natural-language text query for text-to-image semantic search.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of top image matches to show for text-to-image search (default: 3).",
    )
    return parser.parse_args(argv)


def create_demo_images(target_dir: Path) -> None:
    """Generate clean synthetic gate-scene demo PNGs if no sample images exist."""
    target_dir.mkdir(parents=True, exist_ok=True)

    # 1. White license plate on dark bumper
    plate_img = Image.new("RGB", (320, 200), color=(35, 38, 45))
    draw = ImageDraw.Draw(plate_img)
    draw.rectangle([45, 65, 275, 135], fill=(245, 245, 245), outline=(20, 20, 20), width=3)
    draw.rectangle([48, 68, 68, 132], fill=(25, 75, 175))
    draw.text((82, 92), "MH 46 BG 4821", fill=(15, 15, 15))
    plate_img.save(target_dir / "license_plate_day.png")

    # 2. Blue corrugated shipping container panel with ISO code
    container_img = Image.new("RGB", (320, 200), color=(24, 92, 158))
    draw = ImageDraw.Draw(container_img)
    for x in range(15, 320, 28):
        draw.line([(x, 0), (x, 200)], fill=(18, 72, 128), width=6)
    draw.text((40, 50), "MSKU 904321 7", fill=(245, 245, 245))
    draw.text((40, 72), "45G1", fill=(230, 230, 230))
    container_img.save(target_dir / "blue_container_ccr.png")

    # 3. Nighttime headlight glare
    glare_img = Image.new("RGB", (320, 200), color=(10, 12, 20))
    draw = ImageDraw.Draw(glare_img)
    for radius, color in [(65, (70, 70, 95)), (45, (165, 165, 190)), (25, (255, 252, 220))]:
        draw.ellipse([90 - radius, 100 - radius, 90 + radius, 100 + radius], fill=color)
        draw.ellipse([230 - radius, 100 - radius, 230 + radius, 100 + radius], fill=color)
    glare_img.save(target_dir / "night_headlight_glare.png")

    # 4. Red stop barrier sign
    barrier_img = Image.new("RGB", (320, 200), color=(215, 222, 228))
    draw = ImageDraw.Draw(barrier_img)
    draw.rectangle([0, 145, 320, 200], fill=(90, 95, 100))
    for i, x in enumerate(range(20, 300, 40)):
        stripe_color = (210, 35, 35) if i % 2 == 0 else (250, 250, 250)
        draw.rectangle([x, 95, x + 40, 118], fill=stripe_color)
    draw.ellipse([125, 20, 195, 90], fill=(205, 30, 30), outline=(255, 255, 255), width=4)
    draw.text((146, 50), "STOP", fill=(255, 255, 255))
    barrier_img.save(target_dir / "red_stop_barrier.png")


def load_images(image_dir: Path) -> list[tuple[str, Image.Image]]:
    """Load RGB images from image_dir, generating demo PNGs if default dir is empty."""
    if not image_dir.exists():
        if image_dir.resolve() == SAMPLE_IMAGES_DIR.resolve():
            create_demo_images(image_dir)
        else:
            raise FileNotFoundError(f"Image directory does not exist: {image_dir}")

    image_paths = sorted(
        path for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not image_paths and image_dir.resolve() == SAMPLE_IMAGES_DIR.resolve():
        create_demo_images(image_dir)
        image_paths = sorted(
            path for path in image_dir.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        )

    if not image_paths:
        raise RuntimeError(
            f"No supported images ({', '.join(sorted(SUPPORTED_EXTENSIONS))}) found in {image_dir}"
        )

    loaded: list[tuple[str, Image.Image]] = []
    for path in image_paths:
        with Image.open(path) as img:
            loaded.append((path.name, img.convert("RGB")))
    return loaded


def load_clip_model(model_name: str):
    """Load a multimodal CLIP SentenceTransformer model."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "sentence-transformers is not installed. Run: pip install -r requirements.txt"
        ) from exc

    try:
        return SentenceTransformer(model_name)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load CLIP model '{model_name}': {exc}\n"
            "Ensure internet access on first run to download the model weights."
        ) from exc


def softmax_probs(scores: np.ndarray, temperature: float = 0.05) -> np.ndarray:
    """Convert cosine similarity scores to confidence probabilities."""
    scaled = (scores - np.max(scores)) / temperature
    exp_vals = np.exp(scaled)
    return exp_vals / np.sum(exp_vals)


def print_section(title: str) -> None:
    """Print a formatted section header."""
    print(f"\n{'=' * 72}")
    print(title)
    print("=" * 72)


def main(argv: list[str] | None = None) -> int:
    """Run image-to-text, text-to-image, and image-to-image semantic demos."""
    args = parse_args(argv)
    if args.top_k < 1:
        print("Error: --top-k must be at least 1.", file=sys.stderr)
        return 1

    try:
        images = load_images(args.image_dir)
        model = load_clip_model(args.model)
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    names = [name for name, _ in images]
    pil_images = [img for _, img in images]

    print(f"Model: {args.model} | Loaded {len(names)} image(s) from {args.image_dir}")
    print(
        "Note: Replace synthetic demo PNGs or pass --image-dir with real ANPR/CCR photos "
        "for production-grade accuracy."
    )

    image_vectors = np.asarray(
        model.encode(pil_images, convert_to_numpy=True, normalize_embeddings=True),
        dtype=np.float32,
    )
    label_vectors = np.asarray(
        model.encode(CANDIDATE_SCENE_LABELS, convert_to_numpy=True, normalize_embeddings=True),
        dtype=np.float32,
    )

    # 1. Image-to-Text zero-shot semantic tagging
    print_section(f"1. Image-to-Text Zero-Shot Tagging (dim={image_vectors.shape[1]})")
    sim_matrix = image_vectors @ label_vectors.T
    for idx, name in enumerate(names):
        probs = softmax_probs(sim_matrix[idx])
        best_idx = int(np.argmax(sim_matrix[idx]))
        print(f"\nImage: {name}")
        print(
            f"  Best match: \"{CANDIDATE_SCENE_LABELS[best_idx]}\" "
            f"(cosine={sim_matrix[idx, best_idx]:.4f}, confidence={probs[best_idx]:.1%})"
        )
        for label_idx, label in enumerate(CANDIDATE_SCENE_LABELS):
            print(
                f"    - {label:<46} cos={sim_matrix[idx, label_idx]:.4f} "
                f"prob={probs[label_idx]:.1%}"
            )

    # 2. Text-to-Image semantic search
    print_section("2. Text-to-Image Semantic Search")
    print(f"Query: \"{args.query}\"")
    query_vector = np.asarray(
        model.encode([args.query], convert_to_numpy=True, normalize_embeddings=True),
        dtype=np.float32,
    )[0]
    query_scores = image_vectors @ query_vector
    top_k = min(args.top_k, len(names))
    ranked = np.argsort(query_scores)[::-1][:top_k]
    for rank, img_idx in enumerate(ranked, start=1):
        print(f"{rank}. [cosine={query_scores[img_idx]:.4f}] {names[img_idx]}")

    # 3. Image-to-Image visual similarity matrix
    print_section("3. Image-to-Image Visual Similarity Matrix")
    img_sim = image_vectors @ image_vectors.T
    header = f"{'Image':<25} " + " ".join(f"{name[:10]:>11}" for name in names)
    print(header)
    print("-" * len(header))
    for i, name in enumerate(names):
        row_scores = " ".join(f"{img_sim[i, j]:>11.4f}" for j in range(len(names)))
        print(f"{name:<25} {row_scores}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
