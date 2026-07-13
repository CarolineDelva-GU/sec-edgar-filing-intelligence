import json
import faiss
import numpy as np
from pathlib import Path

from retrieval.embeddings import embed_texts


ROOT_DIR = Path(__file__).resolve().parent.parent

CHUNKS_FILE = ROOT_DIR / "1_data" / "unstructured" / "processed" / "chunks.json"

INDEX_FILE = ROOT_DIR / "1_data" / "vector_store" / "index.faiss"

EMBEDDINGS_FILE = (
    ROOT_DIR
    / "1_data"
    / "vector_store"
    / "embeddings.npy"
)


def batch_embed_texts(
    texts,
    batch_size=100
):
    all_embeddings = []

    for i in range(
        0,
        len(texts),
        batch_size
    ):

        batch = texts[
            i:i + batch_size
        ]

        embeddings = embed_texts(
            batch
        )

        all_embeddings.extend(
            embeddings
        )

        print(
            f"Embedded {min(i + batch_size, len(texts))}/{len(texts)}"
        )

    return all_embeddings


def build_vector_store():

    with open(CHUNKS_FILE, "r") as f:
        chunks = json.load(f)

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    embeddings = batch_embed_texts(
        texts
    )

    vectors = np.array(
        embeddings,
        dtype="float32"
    )

    INDEX_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    np.save(
        EMBEDDINGS_FILE,
        vectors
    )

    dimension = vectors.shape[1]

    index = faiss.IndexFlatL2(
        dimension
    )

    index.add(vectors)

    faiss.write_index(
        index,
        str(INDEX_FILE)
    )

    print(
        f"Indexed {len(chunks)} chunks"
    )

    print(
        f"Saved embeddings: {EMBEDDINGS_FILE}"
    )


if __name__ == "__main__":
    build_vector_store()
