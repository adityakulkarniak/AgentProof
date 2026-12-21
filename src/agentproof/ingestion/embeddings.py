
from langchain_ollama import OllamaEmbeddings


EMBEDDING_MODEL = "nomic-embed-text"
OLLAMA_BASE_URL = "http://localhost:11434"
EXPECTED_DIMENSIONS = 768


class EmbeddingService:
    """Generate text embeddings using a local Ollama model."""

    def __init__(self) -> None:
        self.model = OllamaEmbeddings(
            model=EMBEDDING_MODEL,
            base_url=OLLAMA_BASE_URL,
        )

    def embed_text(self, text: str) -> list[float]:
        """Generate one embedding for a text string."""

        if not text.strip():
            raise ValueError("Cannot embed empty text.")

        vector = self.model.embed_query(text)

        if len(vector) != EXPECTED_DIMENSIONS:
            raise ValueError(
                f"Expected {EXPECTED_DIMENSIONS} dimensions, "
                f"received {len(vector)}."
            )

        return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for multiple document chunks."""

        if not texts:
            return []

        if any(not text.strip() for text in texts):
            raise ValueError("Document texts cannot contain empty strings.")

        vectors = self.model.embed_documents(texts)

        if len(vectors) != len(texts):
            raise ValueError("Embedding count does not match text count.")

        for vector in vectors:
            if len(vector) != EXPECTED_DIMENSIONS:
                raise ValueError(
                    f"Expected {EXPECTED_DIMENSIONS} dimensions, "
                    f"received {len(vector)}."
                )

        return vectors
