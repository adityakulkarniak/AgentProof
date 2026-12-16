
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from agentproof.db.base import Base
from agentproof.db.models import Ticket
from agentproof.schemas.ticket import TicketCreate
from agentproof.services.ticket_service import (
    create_ticket,
    get_ticket_by_id,
    get_all_tickets,
)


@pytest.fixture
def db_session():
    # Create an isolated, in-memory SQLite database for this test.
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    TestingSessionLocal = sessionmaker(
        bind=engine,
        autoflush=False,
        expire_on_commit=False,
    )

    Base.metadata.create_all(bind=engine)

    with TestingSessionLocal() as db:
        yield db

    Base.metadata.drop_all(bind=engine)
    engine.dispose()


def test_create_ticket(db_session):
    ticket_data = TicketCreate(
        title="Login problem",
        description="I cannot access my account.",
    )

    created_ticket = create_ticket(db_session, ticket_data)

    assert created_ticket.id is not None
    assert created_ticket.title == "Login problem"
    assert created_ticket.description == "I cannot access my account."
    assert created_ticket.status == "open"
    assert created_ticket.priority == "normal"


def test_get_ticket_by_id(db_session):
    ticket_data = TicketCreate(
        title="Payment problem",
        description="My payment failed.",
    )

    created_ticket = create_ticket(db_session, ticket_data)

    retrieved_ticket = get_ticket_by_id(
        db_session,
        created_ticket.id,
    )

    assert retrieved_ticket is not None
    assert retrieved_ticket.id == created_ticket.id
    assert retrieved_ticket.title == "Payment problem"


def test_get_ticket_by_id_returns_none_when_missing(db_session):
    result = get_ticket_by_id(db_session, 9999)

    assert result is None


def test_get_all_tickets(db_session):
    first_ticket = TicketCreate(
        title="Login problem",
        description="Cannot log in.",
    )
    second_ticket = TicketCreate(
        title="Payment problem",
        description="Payment failed.",
    )

    create_ticket(db_session, first_ticket)
    create_ticket(db_session, second_ticket)

    tickets = get_all_tickets(db_session)

    assert len(tickets) == 2
    assert tickets[0].title == "Login problem"
    assert tickets[1].title == "Payment problem"
