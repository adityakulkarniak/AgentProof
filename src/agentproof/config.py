
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Central configuration for AgentProof.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # PostgreSQL
    db_user: str
    db_password: SecretStr
    db_host: str
    db_port: int
    db_name: str

    # AI provider
    ai_provider: str = "ollama"

    # Local Ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3:1.7b"
    ollama_timeout_seconds: float = 120.0

    # Cloudflare Workers AI
    cloudflare_account_id: str | None = None
    cloudflare_api_token: SecretStr | None = None
    cloudflare_api_base_url: str = (
        "https://api.cloudflare.com/client/v4"
    )
    cloudflare_chat_model: str = (
        "@cf/google/gemma-4-26b-a4b-it"
    )
    cloudflare_embedding_model: str = (
        "@cf/baai/bge-base-en-v1.5"
    )

    # Observability
    log_level: str = "INFO"

    # LangSmith
    langsmith_enabled: bool = False
    langsmith_api_key: SecretStr | None = None
    langsmith_endpoint: str = (
        "https://api.smith.langchain.com"
    )
    langsmith_project: str = "agentproof"


settings = Settings()
