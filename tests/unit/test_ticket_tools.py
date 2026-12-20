
import json
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import patch

from sqlalchemy.exc import SQLAlchemyError

from agentproof.ai.tools.ticket_tools import get_ticket


def create_mock_ticket():
    """Create a fake ticket object for isolated testing."""

    now = datetime.now(timezone.utc)

    return SimpleNamespace(
        id=3,
        title="AgentProof API test",
        description="Testing the ticket lookup tool.",
        status="open",
        priority="normal",
        created_at=now,
        updated_at=now,
    )


def test_get_ticket_returns_existing_ticket():
    mock_ticket = create_mock_ticket()

    with (
        patch(
            "agentproof.ai.tools.ticket_tools.SessionLocal"
        ) as mock_session_local,
        patch(
            "agentproof.ai.tools.ticket_tools.get_ticket_by_id",
            return_value=mock_ticket,
        ) as mock_get_ticket,
    ):
        mock_session_local.return_value.__enter__.return_value = object()

        result = get_ticket.invoke({"ticket_id": 3})

    data = json.loads(result)

    assert data["found"] is True
    assert data["ticket"]["id"] == 3
    assert data["ticket"]["title"] == "AgentProof API test"
    assert data["ticket"]["status"] == "open"
    assert data["ticket"]["priority"] == "normal"

    mock_get_ticket.assert_called_once()


def test_get_ticket_returns_not_found():
    with (
        patch(
            "agentproof.ai.tools.ticket_tools.SessionLocal"
        ) as mock_session_local,
        patch(
            "agentproof.ai.tools.ticket_tools.get_ticket_by_id",
            return_value=None,
        ),
    ):
        mock_session_local.return_value.__enter__.return_value = object()

        result = get_ticket.invoke({"ticket_id": 999999})

    data = json.loads(result)

    assert data["found"] is False
    assert "No ticket found" in data["message"]


def test_get_ticket_rejects_invalid_id():
    with patch(
        "agentproof.ai.tools.ticket_tools.SessionLocal"
    ) as mock_session_local:

        result = get_ticket.invoke({"ticket_id": 0})

    data = json.loads(result)

    assert data["found"] is False
    assert "positive integer" in data["error"]

    # Invalid input must not open a database session.
    mock_session_local.assert_not_called()


def test_get_ticket_handles_database_error():
    with (
        patch(
            "agentproof.ai.tools.ticket_tools.SessionLocal"
        ) as mock_session_local,
        patch(
            "agentproof.ai.tools.ticket_tools.get_ticket_by_id",
            side_effect=SQLAlchemyError("Database unavailable"),
        ),
    ):
        mock_session_local.return_value.__enter__.return_value = object()

        result = get_ticket.invoke({"ticket_id": 3})

    data = json.loads(result)

    assert data["found"] is False
    assert data["error"] == "The ticket database lookup failed."
