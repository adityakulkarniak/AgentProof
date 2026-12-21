
import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from agentproof.ai.graphs import ticket_nodes
from agentproof.schemas.ai import AIClassification


def make_classification():
    return AIClassification(
        answer="The model-generated answer.",
        intent="general_question",
        priority="low",
        requires_human=True,
        reason="The model could not verify the ticket.",
    )


def make_state(message, ticket_id=None):
    return {
        "message": message,
        "classification": make_classification(),
        "ticket_id": ticket_id,
        "ticket_data": None,
        "requires_human": False,
        "final_response": None,
        "model": None,
        "input_tokens": 0,
        "output_tokens": 0,
        "error": None,
    }


@pytest.mark.parametrize(
    "message, expected_ticket_id",
    [
        ("Find ticket 3", 3),
        ("Show ticket ID 3", 3),
        ("Investigate ticket number 12", 12),
        ("Please check ticket #25", 25),
        ("The ticket id is 8", 8),
        ("I cannot access my account", None),
        ("Compare ticket 3 and ticket 4", None),
        ("Find ticket 0", None),
    ],
)
def test_detect_ticket_reference(message, expected_ticket_id):
    state = make_state(message)

    result = ticket_nodes.detect_ticket_reference(state)

    assert result == {"ticket_id": expected_ticket_id}


def test_investigate_ticket_returns_database_result(monkeypatch):
    expected_result = {
        "found": True,
        "ticket": {
            "id": 3,
            "title": "Unable to access account",
            "status": "open",
            "priority": "high",
        },
    }

    fake_tool = MagicMock()
    fake_tool.ainvoke = AsyncMock(
        return_value=json.dumps(expected_result)
    )

    monkeypatch.setattr(ticket_nodes, "get_ticket", fake_tool)

    state = make_state("Find ticket 3", ticket_id=3)

    result = asyncio.run(ticket_nodes.investigate_ticket(state))

    assert result["ticket_data"] == expected_result
    assert result["error"] is None

    fake_tool.ainvoke.assert_awaited_once_with({"ticket_id": 3})


def test_investigate_ticket_skips_lookup_without_id(monkeypatch):
    fake_tool = MagicMock()
    fake_tool.ainvoke = AsyncMock()

    monkeypatch.setattr(ticket_nodes, "get_ticket", fake_tool)

    state = make_state("I need help with my account")
    state["classification"] = None

    result = asyncio.run(ticket_nodes.investigate_ticket(state))

    assert result == {"ticket_data": None}
    fake_tool.ainvoke.assert_not_awaited()


def test_investigate_ticket_handles_tool_failure(monkeypatch):
    fake_tool = MagicMock()
    fake_tool.ainvoke = AsyncMock(
        side_effect=RuntimeError("Database unavailable")
    )

    monkeypatch.setattr(ticket_nodes, "get_ticket", fake_tool)

    state = make_state("Find ticket 3", ticket_id=3)

    result = asyncio.run(ticket_nodes.investigate_ticket(state))

    assert result["ticket_data"]["found"] is False
    assert result["error"] == "Ticket investigation failed."


def test_format_ticket_response_when_ticket_is_found():
    state = make_state("Find ticket 3", ticket_id=3)

    state["ticket_data"] = {
        "found": True,
        "ticket": {
            "id": 3,
            "title": "Unable to access account",
            "status": "open",
            "priority": "high",
        },
    }

    result = ticket_nodes.format_ticket_response(state)

    assert result["final_response"] == (
        "I found your ticket.\n\n"
        "Ticket ID: 3\n"
        "Title: Unable to access account\n"
        "Status: open\n"
        "Priority: high"
    )

    assert result["requires_human"] is False
    assert result["classification"].requires_human is False
    assert result["classification"].intent == "general_question"
    assert result["classification"].priority == "low"
    assert result["classification"].answer == result["final_response"]
    assert "successfully retrieved" in result["classification"].reason


def test_format_ticket_response_when_ticket_is_not_found():
    state = make_state("Find ticket 999", ticket_id=999)

    state["ticket_data"] = {
        "found": False,
        "message": "No ticket found with ID 999.",
    }

    result = ticket_nodes.format_ticket_response(state)

    assert result["final_response"] == "No ticket found with ID 999."
    assert result["requires_human"] is False
    assert result["classification"].requires_human is False
    assert result["classification"].answer == result["final_response"]
    assert "No ticket" in result["classification"].reason


def test_format_ticket_response_when_lookup_fails():
    state = make_state("Find ticket 3", ticket_id=3)

    state["ticket_data"] = {
        "found": False,
        "error": "Ticket investigation failed.",
    }

    result = ticket_nodes.format_ticket_response(state)

    assert "problem" in result["final_response"]
    assert result["requires_human"] is True
    assert result["classification"].requires_human is True
    assert result["classification"].answer == result["final_response"]


def test_format_ticket_response_when_ticket_data_is_invalid():
    state = make_state("Find ticket 3", ticket_id=3)
    state["ticket_data"] = None

    result = ticket_nodes.format_ticket_response(state)

    assert "could not retrieve" in result["final_response"]
    assert result["requires_human"] is True
    assert result["classification"].requires_human is True


def test_format_ticket_response_when_ticket_object_is_invalid():
    state = make_state("Find ticket 3", ticket_id=3)

    state["ticket_data"] = {
        "found": True,
        "ticket": "invalid ticket object",
    }

    result = ticket_nodes.format_ticket_response(state)

    assert "incomplete information" in result["final_response"]
    assert result["requires_human"] is True
    assert result["classification"].requires_human is True
