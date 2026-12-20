
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient

from agentproof.main import app
from agentproof.api.routes import ai as ai_route
from agentproof.schemas.ai import (
    AIChatResponse,
    AIClassification,
    AIUsage,
)


client = TestClient(app)


def test_ai_chat_endpoint_returns_successful_response(monkeypatch):
    # Arrange: create the structured response returned by the AI service.
    fake_response = AIChatResponse(
        answer="Please use the password recovery process.",
        classification=AIClassification(
            answer="Please use the password recovery process.",
            intent="login_issue",
            priority="normal",
            requires_human=False,
            reason="The customer reports a login problem.",
        ),
        model="qwen3:1.7b",
        usage=AIUsage(
            input_tokens=30,
            output_tokens=12,
        ),
    )

    # Mock the AI service so this test does not call the real Ollama model.
    fake_generate_response = AsyncMock(return_value=fake_response)

    monkeypatch.setattr(
        ai_route.ai_service,
        "generate_response",
        fake_generate_response,
    )

    # Act: send a request to the API endpoint.
    response = client.post(
        "/ai/chat",
        json={
            "message": "I cannot log into my account."
        },
    )

    # Assert: verify the HTTP response.
    assert response.status_code == 200

    data = response.json()

    # Verify the customer-facing answer.
    assert data["answer"] == (
        "Please use the password recovery process."
    )

    # Verify the structured classification.
    assert data["classification"]["answer"] == (
        "Please use the password recovery process."
    )
    assert data["classification"]["intent"] == "login_issue"
    assert data["classification"]["priority"] == "normal"
    assert data["classification"]["requires_human"] is False
    assert data["classification"]["reason"] == (
        "The customer reports a login problem."
    )

    # Verify model information and token usage.
    assert data["model"] == "qwen3:1.7b"
    assert data["usage"]["input_tokens"] == 30
    assert data["usage"]["output_tokens"] == 12

    # Verify that the service received the correct customer message.
    fake_generate_response.assert_awaited_once_with(
        "I cannot log into my account."
    )


def test_ai_chat_endpoint_rejects_empty_message():
    # Act: send an invalid request.
    response = client.post(
        "/ai/chat",
        json={
            "message": ""
        },
    )

    # Assert: FastAPI/Pydantic should reject the request.
    assert response.status_code == 422


def test_ai_chat_endpoint_returns_503_when_ollama_fails(monkeypatch):
    # Arrange: simulate an unavailable Ollama server.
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

    # Act: send a request to the API.
    response = client.post(
        "/ai/chat",
        json={
            "message": "Hello"
        },
    )

    # Assert: the API should return HTTP 503.
    assert response.status_code == 503

    assert response.json()["detail"] == (
        "Could not connect to the Ollama server."
    )

    fake_generate_response.assert_awaited_once_with("Hello")
