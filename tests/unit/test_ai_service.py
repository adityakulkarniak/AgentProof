
import asyncio
from unittest.mock import AsyncMock

import pytest

from agentproof.services.ai_service import AIService


def test_ai_service_returns_formatted_response(monkeypatch):
    # Arrange: prepare a fake Ollama response containing valid JSON.
    fake_ollama_response = {
        "message": {
            "content": """
            {
                "answer": "Please use the password recovery process.",
                "intent": "login_issue",
                "priority": "normal",
                "requires_human": false,
                "reason": "The customer reports a login problem."
            }
            """
        },
        "model": "qwen3:1.7b",
        "prompt_eval_count": 25,
        "eval_count": 45,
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

    # Act: call the AI service.
    response = asyncio.run(
        service.generate_response(
            "I cannot log into my account."
        )
    )

    # Assert: verify the customer-facing answer.
    assert response.answer == (
        "Please use the password recovery process."
    )

    # Verify structured classification.
    assert response.classification.intent == "login_issue"
    assert response.classification.priority == "normal"
    assert response.classification.requires_human is False
    assert response.classification.reason == (
        "The customer reports a login problem."
    )

    # Verify model information and token usage.
    assert response.model == "qwen3:1.7b"
    assert response.usage.input_tokens == 25
    assert response.usage.output_tokens == 45

    # Verify that Ollama was called with a JSON schema.
    fake_chat.assert_awaited_once()

    call_kwargs = fake_chat.await_args.kwargs

    assert "format_schema" in call_kwargs
    assert call_kwargs["format_schema"]["type"] == "object"


def test_ai_service_handles_unexpected_model_response(monkeypatch):
    # Arrange: simulate an unexpected response from Ollama.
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

    # Act and Assert: the service should raise a clear error.
    with pytest.raises(
        RuntimeError,
        match="invalid structured response",
    ):
        asyncio.run(
            service.generate_response("Hello")
        )

    fake_chat.assert_awaited_once()
