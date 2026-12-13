"""Local FastEmbed implementation of the existing 384-D MiniLM vectors."""
from functools import lru_cache

from fastembed import TextEmbedding
from langchain_core.embeddings import Embeddings


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def _load_model():
    # FastEmbed uses ONNX Runtime rather than the much heavier PyTorch stack.
    return TextEmbedding(
        model_name=MODEL_NAME,
        threads=1,
    )


class LocalEmbeddings(Embeddings):
    """Generate 384-dimensional vectors locally, without HF inference API."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return [vector.tolist() for vector in _load_model().embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


embeddings = LocalEmbeddings()
