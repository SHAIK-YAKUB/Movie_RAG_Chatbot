"""Sentence Transformer embeddings and FAISS vector index for movie retrieval."""

from __future__ import annotations

from typing import Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


class MovieVectorStore:
    """Generates Sentence Transformer embeddings and searches them via FAISS."""

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME) -> None:
        self.model_name = model_name
        try:
            # Prefer cached local weights when available to avoid slow Hub network retries.
            self.model = SentenceTransformer(model_name, local_files_only=True)
        except Exception:
            self.model = SentenceTransformer(model_name)
        self.index: faiss.IndexFlatIP | None = None
        self.documents: list[dict[str, Any]] = []

    def build_index(self, documents: list[dict[str, Any]]) -> None:
        """Encode movie text documents and store them in a FAISS inner-product index."""
        if not documents:
            raise ValueError("Cannot build FAISS index from an empty document list.")

        self.documents = documents
        texts = [doc["text"] for doc in documents]

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        embeddings = np.asarray(embeddings, dtype=np.float32)

        dimension = embeddings.shape[1]
        # Vectors are L2-normalized, so inner product equals cosine similarity.
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings)

    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Retrieve the top-k most similar movie documents for a user query."""
        if self.index is None or not self.documents:
            raise RuntimeError("Vector index has not been built yet. Call build_index() first.")

        cleaned_query = query.strip()
        if not cleaned_query:
            return []

        k = min(max(1, top_k), len(self.documents))
        query_vec = self.model.encode(
            [cleaned_query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        query_vec = np.asarray(query_vec, dtype=np.float32)

        scores, indices = self.index.search(query_vec, k)

        results: list[dict[str, Any]] = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
            if idx < 0 or idx >= len(self.documents):
                continue
            doc = self.documents[idx]
            results.append(
                {
                    "rank": rank,
                    "score": float(score),
                    "movie_id": doc.get("movie_id"),
                    "title": doc.get("title"),
                    "release_year": doc.get("release_year"),
                    "director": doc.get("director"),
                    "genre": doc.get("genre"),
                    "text": doc["text"],
                }
            )
        return results
