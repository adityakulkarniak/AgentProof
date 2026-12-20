from typing import Any

import httpx

from agentproof.config import settings


class OllamaClient:
    """
    Client responsible for communicating with the local Ollama API.
    """

    def __init__(self) -> None:
        self.base_url = settings.ollama_base_url.rstrip("/")
        self.model = settings.ollama_model
        self.timeout = settings.ollama_timeout_seconds

    async def chat(
        self,
        messages: list[dict[str, str]],
        format_schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Send conversation messages to Ollama and return its response.

        Optionally request output matching a JSON schema.
        """

        url = f"{self.base_url}/api/chat"

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
        }

        if format_schema is not None:
            payload["format"] = format_schema

        try:
            async with httpx.AsyncClient(
                timeout=self.timeout
            ) as client:
                response = await client.post(
                    url,
                    json=payload,
                )

                response.raise_for_status()

                return response.json()

        except httpx.TimeoutException as exc:
            raise RuntimeError(
                "Ollama request timed out."
            ) from exc

        except httpx.HTTPStatusError as exc:
            raise RuntimeError(
                f"Ollama returned HTTP {exc.response.status_code}."
            ) from exc

        except httpx.RequestError as exc:
            raise RuntimeError(
                "Could not connect to the Ollama server."
            ) from exc