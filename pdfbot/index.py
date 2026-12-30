"""Chunking + embedding index.

Stage 2 of the pipeline: split pages into overlapping chunks, embed with a
Sentence Transformer, store vectors for cosine-similarity retrieval.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .ingest import Document

MODEL_NAME = "all-MiniLM-L6-v2"  # same family used in 2023 internship
CHUNK_SIZE = 500          # chars
CHUNK_OVERLAP = 100


@dataclass
class Chunk:
    text: str
    doc_path: str
    page_number: int
    source: str  # text-layer | ocr


def chunk_document(doc: Document) -> list[Chunk]:
    chunks = []
    for page in doc.pages:
        text = page.text
        if not text:
            continue
        for start in range(0, len(text), CHUNK_SIZE - CHUNK_OVERLAP):
            piece = text[start : start + CHUNK_SIZE].strip()
            if len(piece) < 30:
                continue
            chunks.append(
                Chunk(
                    text=piece,
                    doc_path=doc.path,
                    page_number=page.page_number,
                    source=page.source,
                )
            )
    return chunks


class VectorIndex:
    def __init__(self, model_name: str = MODEL_NAME):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.chunks: list[Chunk] = []
        self.embeddings: np.ndarray | None = None
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        self.tfidf_matrix = None

    def build(self, docs: list[Document]) -> "VectorIndex":
        for doc in docs:
            self.chunks.extend(chunk_document(doc))
        texts = [c.text for c in self.chunks]
        self.embeddings = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
        self.tfidf_matrix = self.tfidf.fit_transform(texts)
        return self

    def save(self, path: str | Path) -> None:
        with open(path, "wb") as f:
            pickle.dump(
                {
                    "chunks": self.chunks,
                    "embeddings": self.embeddings,
                    "tfidf": self.tfidf,
                    "tfidf_matrix": self.tfidf_matrix,
                },
                f,
            )

    @classmethod
    def load(cls, path: str | Path, model_name: str = MODEL_NAME) -> "VectorIndex":
        idx = cls(model_name)
        with open(path, "rb") as f:
            data = pickle.load(f)
        idx.chunks = data["chunks"]
        idx.embeddings = data["embeddings"]
        idx.tfidf = data["tfidf"]
        idx.tfidf_matrix = data["tfidf_matrix"]
        return idx

    # ---------- retrieval ----------

    def _dense_scores(self, query: str) -> np.ndarray:
        q = self.model.encode([query], normalize_embeddings=True)[0]
        return self.embeddings @ q  # cosine, since normalized

    def _sparse_scores(self, query: str) -> np.ndarray:
        q = self.tfidf.transform([query])
        return (self.tfidf_matrix @ q.T).toarray().ravel()

    @staticmethod
    def _topk(scores: np.ndarray, top_k: int) -> list[tuple[int, float]]:
        top = np.argsort(-scores)[:top_k]
        return [(int(i), float(scores[i])) for i in top]

    def search_dense(self, query: str, top_k: int = 5) -> list[tuple[Chunk, float]]:
        return [(self.chunks[i], s) for i, s in self._topk(self._dense_scores(query), top_k)]

    def search_keyword(self, query: str, top_k: int = 5) -> list[tuple[Chunk, float]]:
        return [(self.chunks[i], s) for i, s in self._topk(self._sparse_scores(query), top_k)]

    def search_hybrid(
        self, query: str, top_k: int = 5, dense_weight: float = 0.6
    ) -> list[tuple[Chunk, float]]:
        """Fuse dense + sparse rankings with reciprocal-rank fusion.

        RRF is robust to the two score scales being incomparable, which a
        weighted sum of raw scores is not.
        """
        k = 60
        n = len(self.chunks)
        dense = self._topk(self._dense_scores(query), n)
        sparse = self._topk(self._sparse_scores(query), n)

        rrf = np.zeros(n)
        for rank, (idx, _) in enumerate(dense):
            rrf[idx] += dense_weight / (k + rank + 1)
        for rank, (idx, _) in enumerate(sparse):
            rrf[idx] += (1 - dense_weight) / (k + rank + 1)

        return [(self.chunks[i], s) for i, s in self._topk(rrf, top_k)]

    def search(self, query: str, top_k: int = 5, strategy: str = "hybrid") -> list[tuple[Chunk, float]]:
        if strategy == "keyword":
            return self.search_keyword(query, top_k)
        if strategy == "semantic":
            return self.search_dense(query, top_k)
        return self.search_hybrid(query, top_k)
