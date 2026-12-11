"""Sentence embeddings for clustering pain points.

``auto`` uses local sentence-transformers (free, ``pip install painminer[embeddings]``) when it is
installed and falls back to TF-IDF + SVD, which needs nothing extra and clusters short pain
sentences well enough. Voyage and OpenAI embeddings are optional.
"""

from __future__ import annotations

import os
from typing import Protocol

import numpy as np
from numpy.typing import NDArray


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> NDArray[np.float64]: ...


def _normalize(x: NDArray[np.float64]) -> NDArray[np.float64]:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    out: NDArray[np.float64] = x / norms
    return out


class TfidfEmbedder:
    name = "tfidf"

    def embed(self, texts: list[str]) -> NDArray[np.float64]:
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        if not texts:
            return np.zeros((0, 1))
        vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True, min_df=1)
        try:
            m = vec.fit_transform(texts)
        except ValueError:  # all stop words
            return np.ones((len(texts), 1))
        n_comp = min(100, m.shape[1] - 1, len(texts) - 1)
        if n_comp < 2:
            return _normalize(np.asarray(m.toarray(), dtype=np.float64))
        svd = TruncatedSVD(n_components=n_comp, random_state=42)
        return _normalize(np.asarray(svd.fit_transform(m), dtype=np.float64))


class LocalEmbedder:
    name = "local"

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.name = f"local:{model_name}"

    def embed(self, texts: list[str]) -> NDArray[np.float64]:
        arr = self.model.encode(texts, batch_size=64, show_progress_bar=False)
        return _normalize(np.asarray(arr, dtype=np.float64))


class VoyageEmbedder:
    name = "voyage"

    def __init__(self, model_name: str = "voyage-3-lite") -> None:
        import voyageai

        self.client = voyageai.Client(api_key=os.environ.get("VOYAGE_API_KEY"))
        self.model_name = model_name

    def embed(self, texts: list[str]) -> NDArray[np.float64]:
        out: list[list[float]] = []
        for i in range(0, len(texts), 128):
            out.extend(self.client.embed(texts[i : i + 128], model=self.model_name).embeddings)
        return _normalize(np.asarray(out, dtype=np.float64))


class OpenAIEmbedder:
    name = "openai"

    def __init__(self, model_name: str = "text-embedding-3-small") -> None:
        import openai

        self.client = openai.OpenAI()
        self.model_name = model_name

    def embed(self, texts: list[str]) -> NDArray[np.float64]:
        out: list[list[float]] = []
        for i in range(0, len(texts), 512):
            resp = self.client.embeddings.create(model=self.model_name, input=texts[i : i + 512])
            out.extend(d.embedding for d in resp.data)
        return _normalize(np.asarray(out, dtype=np.float64))


def get_embedder(kind: str = "auto", model_name: str = "all-MiniLM-L6-v2") -> Embedder:
    if kind == "tfidf":
        return TfidfEmbedder()
    if kind == "voyage":
        return VoyageEmbedder()
    if kind == "openai":
        return OpenAIEmbedder()
    if kind in ("local", "auto"):
        try:
            return LocalEmbedder(model_name)
        except ImportError:
            if kind == "local":
                raise SystemExit(
                    "Local embeddings need sentence-transformers: pip install 'painminer[embeddings]'"
                ) from None
    return TfidfEmbedder()
