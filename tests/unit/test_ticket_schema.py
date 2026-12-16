
import pytest
from pydantic import ValidationError

from agentproof.schemas.ticket import TicketCreate


def test_valid_ticket_is_accepted():
    ticket = TicketCreate(
        title="  Login problem  ",
        description="  Cannot access my account.  ",
    )

    assert ticket.title == "Login problem"
    assert ticket.description == "Cannot access my account."
    assert ticket.priority == "normal"


def test_empty_title_is_rejected():
    with pytest.raises(ValidationError):
        TicketCreate(
            title="",
            description="Problem",
        )


def test_invalid_priority_is_rejected():
    with pytest.raises(ValidationError):
        TicketCreate(
            title="Login problem",
            description="Cannot access my account.",
            priority="critical",
        )


def test_valid_priorities_are_accepted():
    for priority in ["low", "normal", "high", "urgent"]:
        ticket = TicketCreate(
            title="Login problem",
            description="Cannot access my account.",
            priority=priority,
        )

        assert ticket.priority == priority
