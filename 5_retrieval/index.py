"""Small FAISS index helpers."""

from __future__ import annotations

import faiss
import numpy as np


def normalize_vectors(vectors):
    vectors = np.asarray(vectors, dtype="float32")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return vectors / norms


def load_index(index_path):
    return faiss.read_index(index_path)


def build_index(embeddings):
    vectors = normalize_vectors(embeddings)
    dimension = vectors.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(vectors)

    return index
