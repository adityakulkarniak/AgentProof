
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from agentproof.config import settings


def get_chat_model_name() -> str:
    if settings.ai_provider == "cloudflare":
        return settings.cloudflare_chat_model

    return settings.ollama_model


def build_chat_model(
    *,
    json_mode: bool = False,
    max_tokens: int = 512,
):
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

        model = ChatOpenAI(
            model=settings.cloudflare_chat_model,
            api_key=token.get_secret_value(),
            base_url=base_url,
            temperature=0,
            max_tokens=max_tokens,
        )

        if json_mode:
            return model.bind(
                response_format={"type": "json_object"}
            )

        return model

    if settings.ai_provider != "ollama":
        raise ValueError(
            f"Unsupported AI provider: {settings.ai_provider}"
        )

    options = {
        "model": settings.ollama_model,
        "base_url": settings.ollama_base_url,
        "temperature": 0,
        "num_predict": max_tokens,
        "reasoning": False,
    }

    if json_mode:
        options["format"] = "json"

    return ChatOllama(**options)
