from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Central configuration for AgentProof.

    Values are loaded from environment variables and .env.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # PostgreSQL configuration
    db_user: str
    db_password: SecretStr
    db_host: str
    db_port: int
    db_name: str

    # Local LLM configuration
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3:1.7b"
    ollama_timeout_seconds: float = 120.0

    # Observability
    log_level: str = "INFO"

    # LangSmith configuration
    langsmith_enabled: bool = False
    langsmith_api_key: SecretStr | None = None
    langsmith_endpoint: str = (
        "https://api.smith.langchain.com"
    )
    langsmith_project: str = "agentproof"


settings = Settings()