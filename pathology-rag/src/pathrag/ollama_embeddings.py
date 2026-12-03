"""Адаптер пакетного API Ollama для эмбеддингов LlamaIndex."""
import asyncio

import httpx
from llama_index.core.base.embeddings.base import BaseEmbedding
from pydantic import PositiveInt


class OllamaEmbedding(BaseEmbedding):
    base_url: str
    num_ctx: PositiveInt
    num_batch: PositiveInt

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._get_text_embedding(query)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return await asyncio.to_thread(self._get_query_embedding, query)

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._get_text_embeddings([text])[0]

    def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        response = httpx.post(
            self.base_url.rstrip("/") + "/api/embed",
            json={
                "model": self.model_name,
                "input": texts,
                "truncate": False,
                "options": {"num_ctx": self.num_ctx, "num_batch": self.num_batch},
            },
            timeout=httpx.Timeout(120, connect=5),
        )
        if not response.is_success:
            raise RuntimeError(f"Ollama /api/embed: HTTP {response.status_code}: {response.text}")
        embeddings = response.json().get("embeddings", [])
        if len(embeddings) != len(texts) or any(not vector for vector in embeddings):
            raise ValueError("Ollama вернула неверное число эмбеддингов или пустой вектор")
        return embeddings
