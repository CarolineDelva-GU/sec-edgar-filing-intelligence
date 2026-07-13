"""Build a FAISS vector index for the unstructured SEC filing chunks."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import faiss
import numpy as np


CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from embeddings import EMBEDDING_MODEL, embed_texts  # noqa: E402


ROOT_DIR = CURRENT_DIR.parent
DEFAULT_CHUNKS_FILE = ROOT_DIR / "1_data" / "unstructured" / "processed" / "chunks.json"
DEFAULT_VECTOR_DIR = ROOT_DIR / "1_data" / "vector_store"


def normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype="float32")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return vectors / norms


def batch_path(cache_dir: Path, batch_number: int) -> Path:
    return cache_dir / f"batch_{batch_number:06d}.npy"


def batch_embed_texts(texts: list[str], batch_size: int = 100, cache_dir: Path | None = None) -> np.ndarray:
    if cache_dir is None:
        cache_dir = DEFAULT_VECTOR_DIR / "embedding_batches"
    cache_dir.mkdir(parents=True, exist_ok=True)

    total_batches = math.ceil(len(texts) / batch_size)

    for batch_number, start in enumerate(range(0, len(texts), batch_size)):
        path = batch_path(cache_dir, batch_number)
        if path.exists():
            print(f"Using cached batch {batch_number + 1:,}/{total_batches:,}", flush=True)
            continue

        batch = texts[start:start + batch_size]
        embeddings = np.array(embed_texts(batch), dtype="float32")
        np.save(path, embeddings)
        print(f"Embedded {min(start + batch_size, len(texts)):,}/{len(texts):,}", flush=True)

    arrays = []
    for batch_number in range(total_batches):
        path = batch_path(cache_dir, batch_number)
        if not path.exists():
            raise FileNotFoundError(f"Missing embedding batch cache file: {path}")
        arrays.append(np.load(path))

    return np.vstack(arrays)


def build_vector_store(
    chunks_file: Path = DEFAULT_CHUNKS_FILE,
    output_dir: Path = DEFAULT_VECTOR_DIR,
    batch_size: int = 100,
    limit: int | None = None,
) -> dict:
    chunks = json.loads(chunks_file.read_text(encoding="utf-8"))
    if limit is not None:
        chunks = chunks[:limit]

    if not chunks:
        raise ValueError(f"No chunks found in {chunks_file}")

    output_dir.mkdir(parents=True, exist_ok=True)

    embeddings_file = output_dir / "embeddings.npy"
    index_file = output_dir / "index.faiss"
    metadata_file = output_dir / "index_metadata.json"
    cache_dir = output_dir / "embedding_batches"

    texts = [chunk["text"] for chunk in chunks]
    embeddings = batch_embed_texts(texts, batch_size=batch_size, cache_dir=cache_dir)
    vectors = normalize_vectors(embeddings)

    np.save(embeddings_file, vectors)

    dimension = vectors.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(vectors)
    faiss.write_index(index, str(index_file))

    metadata = {
        "chunks_file": str(chunks_file),
        "index_file": str(index_file),
        "embeddings_file": str(embeddings_file),
        "embedding_model": EMBEDDING_MODEL,
        "metric": "cosine_similarity",
        "chunks_indexed": len(chunks),
        "dimension": dimension,
        "batch_size": batch_size,
        "batch_cache_dir": str(cache_dir),
        "chunk_ids": [chunk.get("id", str(idx)) for idx, chunk in enumerate(chunks)],
    }
    metadata_file.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Indexed {len(chunks):,} chunks")
    print(f"Saved FAISS index: {index_file}")
    print(f"Saved embeddings: {embeddings_file}")
    print(f"Saved metadata: {metadata_file}")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS_FILE)
    parser.add_argument("--output", type=Path, default=DEFAULT_VECTOR_DIR)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--limit", type=int, default=None, help="Optional chunk limit for smoke tests")
    args = parser.parse_args()

    build_vector_store(
        chunks_file=args.chunks,
        output_dir=args.output,
        batch_size=args.batch_size,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
