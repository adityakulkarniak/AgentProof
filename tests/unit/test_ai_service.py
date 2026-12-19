import asyncio
from unittest.mock import AsyncMock

import pytest

from agentproof.services.ai_service import AIService


def test_ai_service_returns_formatted_response(monkeypatch):
    # Arrange: prepare a fake Ollama response.
    fake_ollama_response = {
        "message": {
            "content": "A password reset helps users recover account access."
        },
        "model": "qwen3:1.7b",
        "prompt_eval_count": 25,
        "eval_count": 15,
    }

    service = AIService()

    fake_chat = AsyncMock(
        return_value=fake_ollama_response
    )

    monkeypatch.setattr(
        service.client,
        "chat",
        fake_chat,
    )

    # Act: call the service.
    response = asyncio.run(
        service.generate_response(
            "What is a password reset?"
        )
    )

    # Assert: verify the returned data.
    assert response.answer == (
        "A password reset helps users recover account access."
    )
    assert response.model == "qwen3:1.7b"
    assert response.usage.input_tokens == 25
    assert response.usage.output_tokens == 15

    # Verify the service called the model client.
    fake_chat.assert_awaited_once()


def test_ai_service_handles_unexpected_model_response(monkeypatch):
    service = AIService()

    fake_chat = AsyncMock(
        return_value={
            "unexpected": "response"
        }
    )

    monkeypatch.setattr(
        service.client,
        "chat",
        fake_chat,
    )

    with pytest.raises(
        RuntimeError,
        match="unexpected response format",
    ):
        asyncio.run(
            service.generate_response("Hello")
        )