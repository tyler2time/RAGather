"""
RAGather — The Architect: Embedder

Generates vector embeddings for text chunks using:
  1. Primary: Ollama local endpoint (mxbai-embed-large / nomic-embed-text)
  2. Fallback: sentence-transformers Python library (CPU-based)

Supports batch processing for efficiency.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Optional

import requests

from shared.config import OLLAMA_URL, OLLAMA_EMBED_MODEL

logger = logging.getLogger("architect.embedder")


# ─── Data Classes ────────────────────────────────────────────────────────────


@dataclass
class EmbeddedChunk:
    """A chunk with its computed embedding vector."""

    chunk_id: str
    text: str
    embedding: list[float]
    metadata: dict
    parent_text: Optional[str] = None
    source_file: Optional[str] = None
    model_used: str = ""


# ─── Ollama Backend ──────────────────────────────────────────────────────────


class OllamaEmbedder:
    """Generate embeddings via a local Ollama instance."""

    def __init__(
        self,
        base_url: str = OLLAMA_URL,
        model: str = OLLAMA_EMBED_MODEL,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._endpoint = f"{self.base_url}/api/embed"

    def is_available(self) -> bool:
        """Check if the Ollama server is reachable and the model exists."""
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if r.status_code != 200:
                return False
            models = [m["name"] for m in r.json().get("models", [])]
            # Check for exact or prefix match (e.g. "mxbai-embed-large" matches "mxbai-embed-large:latest")
            return any(self.model in m for m in models)
        except Exception:
            return False

    def embed_single(self, text: str) -> list[float]:
        """Embed a single text string safely."""
        return self._embed_single_safe(text)

    def embed_batch(self, texts: list[str], batch_size: int = 4) -> list[list[float]]:
        """
        Embed multiple texts. Ollama /api/embed supports passing a list of
        inputs in one request, but we chunk into batches for very large sets.
        Uses a small batch size to avoid 400 errors from oversized payloads.
        """
        # Sanitise: truncate oversized chunks and replace empty strings
        MAX_CHARS = 500  # ~150-200 tokens — safely under mxbai-embed-large's 512-token context even for dense symbols
        cleaned = [t[:MAX_CHARS] if len(t) > MAX_CHARS else t for t in texts]
        cleaned = [t if t.strip() else " " for t in cleaned]

        all_embeddings: list[list[float]] = []
        for i in range(0, len(cleaned), batch_size):
            batch = cleaned[i : i + batch_size]
            payload = {"model": self.model, "input": batch}
            r = requests.post(self._endpoint, json=payload, timeout=300)
            if r.status_code == 200:
                data = r.json()
                batch_embs = data.get("embeddings", [])
                if len(batch_embs) == len(batch):
                    all_embeddings.extend(batch_embs)
                    logger.info("Embedded batch %d–%d / %d", i, i + len(batch), len(cleaned))
                    continue

            # Batch failed — fall back to one-at-a-time with aggressive truncation
            logger.warning(
                "Batch %d–%d failed (%s), falling back to single-item embedding",
                i, i + len(batch), r.text[:200] if r.status_code != 200 else "count mismatch",
            )
            for j, text in enumerate(batch):
                emb = self._embed_single_safe(text)
                all_embeddings.append(emb)
                if (i + j + 1) % 50 == 0:
                    logger.info("Embedded %d / %d (single mode)", i + j + 1, len(cleaned))

        return all_embeddings

    def _embed_single_safe(self, text: str) -> list[float]:
        """Embed a single text with aggressive truncation and error recovery."""
        # Try progressively shorter truncations
        cleaned = text.strip() or " "
        for limit in [500, 300, 150]:
            truncated = cleaned[:limit]
            payload = {"model": self.model, "input": truncated}
            r = requests.post(self._endpoint, json=payload, timeout=120)
            if r.status_code == 200:
                embs = r.json().get("embeddings", [])
                if embs:
                    return embs[0]
        # Last resort: return a zero vector (won't match anything but won't crash)
        logger.error("Could not embed text even at 150 chars, using zero vector")
        dim = self._get_embedding_dim()
        return [0.0] * dim

    def _get_embedding_dim(self) -> int:
        """Get the embedding dimension by embedding a trivial string."""
        try:
            payload = {"model": self.model, "input": "test"}
            r = requests.post(self._endpoint, json=payload, timeout=30)
            if r.status_code == 200:
                embs = r.json().get("embeddings", [])
                if embs:
                    return len(embs[0])
        except Exception:
            pass
        return 1024  # default for mxbai-embed-large


# ─── Sentence-Transformers Fallback ──────────────────────────────────────────


class SentenceTransformerEmbedder:
    """
    Fallback embedder using the sentence-transformers library.
    Runs entirely on CPU if no GPU is available.
    """

    DEFAULT_MODEL = "all-MiniLM-L6-v2"

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or self.DEFAULT_MODEL
        self._model = None

    def _load_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer

                logger.info("Loading sentence-transformers model: %s", self.model_name)
                self._model = SentenceTransformer(self.model_name)
            except ImportError:
                raise ImportError(
                    "sentence-transformers is not installed. "
                    "Install it with: pip install sentence-transformers"
                )

    def is_available(self) -> bool:
        try:
            self._load_model()
            return True
        except Exception:
            return False

    def embed_single(self, text: str) -> list[float]:
        self._load_model()
        return self._model.encode(text).tolist()

    def embed_batch(self, texts: list[str], batch_size: int = 64) -> list[list[float]]:
        self._load_model()
        embeddings = self._model.encode(texts, batch_size=batch_size, show_progress_bar=True)
        return [e.tolist() for e in embeddings]


# ─── Unified Embedding Interface ────────────────────────────────────────────


class Embedder:
    """
    Unified embedding interface with automatic fallback:
      Ollama (GPU-accelerated) → sentence-transformers (CPU fallback).
    """

    def __init__(
        self,
        ollama_url: str = OLLAMA_URL,
        ollama_model: str = OLLAMA_EMBED_MODEL,
        st_model: str | None = None,
    ):
        self._ollama = OllamaEmbedder(ollama_url, ollama_model)
        self._st = SentenceTransformerEmbedder(st_model)
        self._active_backend: str = ""
        self._backend = self._resolve_backend()

    def _resolve_backend(self):
        """Pick the best available backend."""
        if self._ollama.is_available():
            self._active_backend = f"ollama/{self._ollama.model}"
            logger.info("Using Ollama backend: %s", self._ollama.model)
            return self._ollama
        if self._st.is_available():
            self._active_backend = f"sentence-transformers/{self._st.model_name}"
            logger.info("Falling back to sentence-transformers: %s", self._st.model_name)
            return self._st
        raise RuntimeError(
            "No embedding backend available. "
            "Either start Ollama with the embedding model, or install sentence-transformers."
        )

    @property
    def model_name(self) -> str:
        return self._active_backend

    def embed_texts(self, texts: list[str], batch_size: int = 4) -> list[list[float]]:
        """Embed a list of texts using the best available backend."""
        return self._backend.embed_batch(texts, batch_size=batch_size)

    def embed_single(self, text: str) -> list[float]:
        """Embed a single text string."""
        return self._backend.embed_single(text)
