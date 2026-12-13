"""Pinecone-hosted embeddings; no local model or Hugging Face inference."""
import os

from pinecone import Pinecone
from langchain_core.embeddings import Embeddings


MODEL_NAME = "llama-text-embed-v2"
EMBEDDING_DIMENSION = 384


class PineconeHosted(Embeddings):
    """Generate query and document vectors through Pinecone Inference."""

    def __init__(self):
        api_key = os.getenv("PINECONE_API_KEY")
        if not api_key:
            raise ValueError("PINECONE_API_KEY is missing from the environment.")
        self.pc = Pinecone(api_key=api_key)

    def _embed(self, texts: list[str], input_type: str) -> list[list[float]]:
        if not texts:
            return []
        response = self.pc.inference.embed(
            model=MODEL_NAME,
            inputs=texts,
            parameters={
                "input_type": input_type,
                "dimension": EMBEDDING_DIMENSION,
                "truncate": "END",
            },
        )
        vectors = []
        for item in response:
            values = item["values"] if isinstance(item, dict) else item.values
            vector = list(values)
            if len(vector) != EMBEDDING_DIMENSION:
                raise ValueError(
                    f"Pinecone returned {len(vector)} dimensions; "
                    f"expected {EMBEDDING_DIMENSION}."
                )
            vectors.append(vector)
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "passage")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "query")[0]


embeddings = PineconeHosted()
