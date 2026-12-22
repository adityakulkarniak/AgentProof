
import asyncio
from unittest.mock import AsyncMock

import pytest

from agentproof.schemas.ai import AIClassification
from agentproof.services.ai_service import AIService


def make_classification():
    return AIClassification(
        answer="Please use the password recovery process.",
        intent="login_issue",
        priority="normal",
        requires_human=False,
        reason="The customer reports a login problem.",
    )


def make_graph_result(final_response=None):
    classification = make_classification()

    return {
        "message": "I cannot log into my account.",
        "classification": classification,
        "ticket_id": None,
        "ticket_data": None,
        "requires_human": False,
        "final_response": final_response,
        "model": "qwen3:1.7b",
        "input_tokens": 25,
        "output_tokens": 45,
        "error": None,
    }


def test_ai_service_returns_classification_response(monkeypatch):
    service = AIService()

    fake_ainvoke = AsyncMock(
        return_value=make_graph_result()
    )

    monkeypatch.setattr(service.graph, "ainvoke", fake_ainvoke)

    response = asyncio.run(
        service.generate_response("I cannot log into my account.")
    )

    assert response.answer == (
        "Please use the password recovery process."
    )
    assert response.classification.intent == "login_issue"
    assert response.classification.answer == response.answer
    assert response.model == "qwen3:1.7b"
    assert response.usage.input_tokens == 25
    assert response.usage.output_tokens == 45

    fake_ainvoke.assert_awaited_once()


def test_ai_service_returns_ticket_investigation_response(monkeypatch):
    service = AIService()

    ticket_response = (
        "I found your ticket.\n\n"
        "Ticket ID: 3\n"
        "Title: Unable to access account\n"
        "Status: open\n"
        "Priority: high"
    )

    fake_ainvoke = AsyncMock(
        return_value=make_graph_result(
            final_response=ticket_response
        )
    )

    monkeypatch.setattr(service.graph, "ainvoke", fake_ainvoke)

    response = asyncio.run(
        service.generate_response("Find ticket 3")
    )

    assert response.answer == ticket_response
    assert response.classification.answer == ticket_response

    fake_ainvoke.assert_awaited_once()


def test_ai_service_handles_missing_classification(monkeypatch):
    service = AIService()

    fake_ainvoke = AsyncMock(
        return_value={"classification": None}
    )

    monkeypatch.setattr(service.graph, "ainvoke", fake_ainvoke)

    with pytest.raises(
        RuntimeError,
        match="could not generate a support response",
    ):
        asyncio.run(service.generate_response("Hello"))

    fake_ainvoke.assert_awaited_once()


def test_ai_service_handles_invalid_graph_result(monkeypatch):
    service = AIService()

    fake_ainvoke = AsyncMock(
        return_value={
            "classification": {"unexpected": "data"},
            "model": "qwen3:1.7b",
            "input_tokens": 10,
            "output_tokens": 10,
        }
    )

    monkeypatch.setattr(service.graph, "ainvoke", fake_ainvoke)

    with pytest.raises(
        RuntimeError,
        match="invalid response",
    ):
        asyncio.run(service.generate_response("Hello"))

    fake_ainvoke.assert_awaited_once()


def test_ai_service_propagates_human_escalation(monkeypatch):
    service = AIService()

    graph_result = make_graph_result()
    graph_result["requires_human"] = True

    fake_ainvoke = AsyncMock(return_value=graph_result)

    monkeypatch.setattr(service.graph, "ainvoke", fake_ainvoke)

    response = asyncio.run(
        service.generate_response("I need help from a human.")
    )

    assert response.requires_human is True
    assert response.classification.requires_human is True

    fake_ainvoke.assert_awaited_once()
