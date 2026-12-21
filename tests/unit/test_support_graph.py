
import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

from agentproof.ai.graphs import support_graph, ticket_nodes


def make_initial_state(message):
    return {
        "message": message,
        "classification": None,
        "ticket_id": None,
        "ticket_data": None,
        "requires_human": False,
        "final_response": None,
        "model": None,
        "input_tokens": 0,
        "output_tokens": 0,
        "error": None,
    }


def test_graph_skips_investigation_without_ticket_id(monkeypatch):
    fake_classify = AsyncMock(return_value={})

    monkeypatch.setattr(
        support_graph,
        "classify_request",
        fake_classify,
    )

    fake_tool = MagicMock()
    fake_tool.ainvoke = AsyncMock()

    monkeypatch.setattr(
        ticket_nodes,
        "get_ticket",
        fake_tool,
    )

    graph = support_graph.build_support_graph()

    result = asyncio.run(
        graph.ainvoke(
            make_initial_state("I cannot access my account.")
        )
    )

    assert result["ticket_id"] is None
    assert result["ticket_data"] is None

    fake_tool.ainvoke.assert_not_awaited()


def test_graph_investigates_ticket_when_id_exists(monkeypatch):
    fake_classify = AsyncMock(return_value={})

    monkeypatch.setattr(
        support_graph,
        "classify_request",
        fake_classify,
    )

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

    monkeypatch.setattr(
        ticket_nodes,
        "get_ticket",
        fake_tool,
    )

    graph = support_graph.build_support_graph()

    result = asyncio.run(
        graph.ainvoke(
            make_initial_state("Find ticket 3")
        )
    )

    assert result["ticket_id"] == 3
    assert result["ticket_data"] == expected_result

    assert result["final_response"] == (
        "I found your ticket.\n\n"
        "Ticket ID: 3\n"
        "Title: Unable to access account\n"
        "Status: open\n"
        "Priority: high"
    )

    fake_tool.ainvoke.assert_awaited_once_with(
        {"ticket_id": 3}
    )
