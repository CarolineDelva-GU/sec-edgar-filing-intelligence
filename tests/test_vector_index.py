import json

import faiss
import numpy as np

from conftest import load_module_from_path


build_index = load_module_from_path("retrieval_build_index", "5_retrieval/build_index.py")


def test_normalize_vectors_handles_zero_rows():
    vectors = np.array([[3.0, 4.0], [0.0, 0.0]], dtype="float32")

    normalized = build_index.normalize_vectors(vectors)

    assert np.allclose(normalized[0], [0.6, 0.8])
    assert np.allclose(normalized[1], [0.0, 0.0])


def test_build_vector_store_writes_aligned_faiss_artifacts(tmp_path, monkeypatch):
    chunks_file = tmp_path / "chunks.json"
    output_dir = tmp_path / "vector_store"
    chunks = [
        {"id": "chunk-a", "text": "Revenue increased."},
        {"id": "chunk-b", "text": "Risk factors include regulation."},
    ]
    chunks_file.write_text(json.dumps(chunks), encoding="utf-8")

    monkeypatch.setattr(
        build_index,
        "embed_texts",
        lambda texts: [[1.0, 0.0], [0.0, 2.0]][: len(texts)],
    )

    metadata = build_index.build_vector_store(chunks_file=chunks_file, output_dir=output_dir, batch_size=2)

    vectors = np.load(output_dir / "embeddings.npy")
    index = faiss.read_index(str(output_dir / "index.faiss"))
    stored_metadata = json.loads((output_dir / "index_metadata.json").read_text(encoding="utf-8"))

    assert metadata["chunks_indexed"] == 2
    assert stored_metadata["chunk_ids"] == ["chunk-a", "chunk-b"]
    assert vectors.shape == (2, 2)
    assert np.allclose(np.linalg.norm(vectors, axis=1), [1.0, 1.0])
    assert index.ntotal == 2
