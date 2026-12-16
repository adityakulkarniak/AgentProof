
from sqlalchemy import select
from sqlalchemy.orm import Session

from agentproof.db.models import Ticket
from agentproof.schemas.ticket import TicketCreate


def create_ticket(db: Session, ticket_data: TicketCreate) -> Ticket:
    ticket = Ticket(
        title=ticket_data.title,
        description=ticket_data.description,
        priority=ticket_data.priority,
    )

    db.add(ticket)

    try:
        db.commit()
    except Exception:
        db.rollback()
        raise

    db.refresh(ticket)

    return ticket


def get_ticket_by_id(db: Session, ticket_id: int) -> Ticket | None:
    statement = select(Ticket).where(Ticket.id == ticket_id)
    ticket = db.scalars(statement).one_or_none()
    return ticket


def get_all_tickets(db: Session) -> list[Ticket]:
    statement = select(Ticket).order_by(Ticket.id)
    tickets = db.scalars(statement).all()
    return list(tickets)
