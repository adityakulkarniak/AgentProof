
from langchain_ollama import OllamaEmbeddings
from langchain_openai import OpenAIEmbeddings

from agentproof.config import settings


EXPECTED_DIMENSIONS = 768


class EmbeddingService:
    """Generate text embeddings using the configured provider."""

    def __init__(self) -> None:
        if settings.ai_provider == "cloudflare":
            account_id = settings.cloudflare_account_id
            token = settings.cloudflare_api_token

            if not account_id or not token:
                raise RuntimeError(
                    "Cloudflare account ID and API token are required."
                )

            base_url = (
                f"{settings.cloudflare_api_base_url.rstrip('/')}"
                f"/accounts/{account_id}/ai/v1"
            )

            self.model = OpenAIEmbeddings(
                model=settings.cloudflare_embedding_model,
                api_key=token.get_secret_value(),
                base_url=base_url,
                check_embedding_ctx_length=False,
                chunk_size=100,
            )

        elif settings.ai_provider == "ollama":
            self.model = OllamaEmbeddings(
                model="nomic-embed-text",
                base_url=settings.ollama_base_url,
            )

        else:
            raise ValueError(
                f"Unsupported AI provider: {settings.ai_provider}"
            )

    def embed_text(self, text: str) -> list[float]:
        if not text.strip():
            raise ValueError("Cannot embed empty text.")

        vector = self.model.embed_query(text)

        if len(vector) != EXPECTED_DIMENSIONS:
            raise ValueError(
                f"Expected {EXPECTED_DIMENSIONS} dimensions, "
                f"received {len(vector)}."
            )

        return vector

    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        if not texts:
            return []

        if any(not text.strip() for text in texts):
            raise ValueError(
                "Document texts cannot contain empty strings."
            )

        vectors = self.model.embed_documents(texts)

        if len(vectors) != len(texts):
            raise ValueError(
                "Embedding count does not match text count."
            )

        for vector in vectors:
            if len(vector) != EXPECTED_DIMENSIONS:
                raise ValueError(
                    f"Expected {EXPECTED_DIMENSIONS} dimensions, "
                    f"received {len(vector)}."
                )

        return vectors
