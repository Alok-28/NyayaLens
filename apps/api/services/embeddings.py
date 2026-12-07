"""
Embedding service backed by Pinecone Inference (hosted embedding models).

Embeddings are computed by Pinecone, not on this server, so the API needs no
PyTorch or local model and fits in a small container. Queries and documents are
embedded with different ``input_type`` values, as the hosted models expect.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from apps.api.config import Settings, get_settings

logger = logging.getLogger("nyayalens.embeddings")

# Inputs per request accepted by Pinecone's hosted embedding models.
MAX_BATCH = 96


class EmbeddingService:
    """Embeds text with the Pinecone-hosted model named in PINECONE_EMBED_MODEL."""

    def __init__(self, settings: Settings | None = None, client: Any | None = None):
        self._settings = settings or get_settings()
        # Any: pinecone.Pinecone, created on first use.
        self._client: Any | None = client

    @property
    def model(self) -> str:
        return self._settings.pinecone_embed_model

    def _pinecone(self) -> Any:
        if self._client is None:
            if not self._settings.pinecone_api_key:
                raise RuntimeError("PINECONE_API_KEY is not set")
            from pinecone import Pinecone

            self._client = Pinecone(api_key=self._settings.pinecone_api_key)
        return self._client

    def embed_sync(self, texts: list[str], input_type: str) -> list[list[float]]:
        """Embed texts in batches. ``input_type`` is "query" or "passage"."""
        client = self._pinecone()
        vectors: list[list[float]] = []
        for start in range(0, len(texts), MAX_BATCH):
            batch = texts[start : start + MAX_BATCH]
            result = client.inference.embed(
                model=self.model,
                inputs=batch,
                parameters={"input_type": input_type, "truncate": "END"},
            )
            vectors.extend(list(item.values) for item in result.data)
        return vectors

    async def encode_query(self, text: str) -> list[float]:
        """Embed one search query without blocking the event loop."""
        vectors = await asyncio.to_thread(self.embed_sync, [text], "query")
        return vectors[0]

    def encode_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed documents for indexing (used by the indexing script)."""
        return self.embed_sync(texts, "passage")


_embedding_service: EmbeddingService | None = None


def get_embedding_service() -> EmbeddingService:
    """Get or create the shared embedding service."""
    global _embedding_service
    if _embedding_service is None:
        _embedding_service = EmbeddingService()
    return _embedding_service
