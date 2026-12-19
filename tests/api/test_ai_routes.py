from unittest.mock import AsyncMock

from fastapi.testclient import TestClient

from agentproof.main import app
from agentproof.api.routes import ai as ai_route
from agentproof.schemas.ai import (
    AIChatResponse,
    AIUsage,
)


client = TestClient(app)


def test_ai_chat_endpoint_returns_successful_response(monkeypatch):
    # Arrange: prepare the response we want the service to return.
    fake_response = AIChatResponse(
        answer="Please use the password recovery process.",
        model="qwen3:1.7b",
        usage=AIUsage(
            input_tokens=30,
            output_tokens=12,
        ),
    )

    fake_generate_response = AsyncMock(
        return_value=fake_response
    )

    monkeypatch.setattr(
        ai_route.ai_service,
        "generate_response",
        fake_generate_response,
    )

    # Act: send a request to the real FastAPI endpoint.
    response = client.post(
        "/ai/chat",
        json={
            "message": "I cannot log into my account."
        },
    )

    # Assert: verify the HTTP response.
    assert response.status_code == 200

    data = response.json()

    assert data["answer"] == (
        "Please use the password recovery process."
    )
    assert data["model"] == "qwen3:1.7b"
    assert data["usage"]["input_tokens"] == 30
    assert data["usage"]["output_tokens"] == 12

    fake_generate_response.assert_awaited_once_with(
        "I cannot log into my account."
    )


def test_ai_chat_endpoint_rejects_empty_message():
    response = client.post(
        "/ai/chat",
        json={
            "message": ""
        },
    )

    assert response.status_code == 422


def test_ai_chat_endpoint_returns_503_when_ollama_fails(monkeypatch):
    fake_generate_response = AsyncMock(
        side_effect=RuntimeError(
            "Could not connect to the Ollama server."
        )
    )

    monkeypatch.setattr(
        ai_route.ai_service,
        "generate_response",
        fake_generate_response,
    )

    response = client.post(
        "/ai/chat",
        json={
            "message": "Hello"
        },
    )

    assert response.status_code == 503

    assert response.json()["detail"] == (
        "Could not connect to the Ollama server."
    )