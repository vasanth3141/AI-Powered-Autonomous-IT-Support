"""EmbeddingProvider abstraction: deterministic mock, local ONNX MiniLM, and Gemini."""

import hashlib
import math
import re
from abc import ABC, abstractmethod

from config.settings import Settings, get_settings

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


class EmbeddingProvider(ABC):
    """Interface for text embedding models."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Vector dimensionality."""

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Return normalized embedding vectors for a list of input strings."""

    def embed_query(self, query: str) -> list[float]:
        """Return a single embedding vector for a search query."""
        return self.embed_texts([query])[0]


class DeterministicMockEmbedder(EmbeddingProvider):
    """Offline hash-projected token embedder for tests and CI (zero model downloads).

    Uses signed feature hashing of unigrams and bigrams into a 384-d unit vector so
    overlapping technical terms produce meaningfully high cosine similarity.
    """

    def __init__(self, dim: int = 384) -> None:
        self._dim = dim

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        tokens = _TOKEN_RE.findall(text.lower())
        features = list(tokens)
        features.extend(f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1))

        if not features:
            vec[0] = 1.0
            return vec

        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self._dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            vec[0] = 1.0
            return vec
        return [v / norm for v in vec]


class LocalOnnxEmbedder(EmbeddingProvider):
    """Local all-MiniLM-L6-v2 embedder powered by ChromaDB's ONNXRuntime bundle."""

    def __init__(self) -> None:
        from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

        self._fn = ONNXMiniLM_L6_V2()

    @property
    def dimension(self) -> int:
        return 384

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._fn(texts)
        return [[float(x) for x in vec] for vec in vectors]


class GeminiEmbedder(EmbeddingProvider):
    """Gemini text embedding provider via google-genai."""

    def __init__(self, api_key: str, model: str = "text-embedding-004") -> None:
        if not api_key.strip():
            raise ValueError("GEMINI_API_KEY is required when EMBEDDING_PROVIDER=gemini.")
        from google import genai

        self._client = genai.Client(api_key=api_key.strip())
        self._model = model

    @property
    def dimension(self) -> int:
        return 768

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        resp = self._client.models.embed_content(model=self._model, contents=texts)
        return [[float(x) for x in emb.values] for emb in resp.embeddings]


def get_embedding_provider(settings: Settings | None = None) -> EmbeddingProvider:
    """Construct the configured EmbeddingProvider."""
    cfg = settings or get_settings()
    if cfg.embedding_provider == "mock":
        return DeterministicMockEmbedder()
    if cfg.embedding_provider == "local":
        return LocalOnnxEmbedder()
    if cfg.embedding_provider == "gemini":
        return GeminiEmbedder(api_key=cfg.gemini_api_key)
    raise ValueError(f"Unsupported EMBEDDING_PROVIDER: {cfg.embedding_provider}")
