
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from agentproof.db.database import get_db
from agentproof.db.models import Ticket
from agentproof.schemas.ticket import TicketCreate, TicketRead
from agentproof.services.ticket_service import (
    create_ticket as create_ticket_service,
    get_all_tickets,
    get_ticket_by_id,
)


router = APIRouter(
    prefix="/tickets",
    tags=["Tickets"],
)


@router.post(
    "",
    response_model=TicketRead,
    status_code=status.HTTP_201_CREATED,
)
def create_ticket_endpoint(
    ticket_data: TicketCreate,
    db: Session = Depends(get_db),
) -> Ticket:

    ticket = create_ticket_service(
        db=db,
        ticket_data=ticket_data,
    )

    return ticket


@router.get(
    "",
    response_model=list[TicketRead],
)
def get_all_tickets_endpoint(
    db: Session = Depends(get_db),
) -> list[Ticket]:

    tickets = get_all_tickets(db)

    return tickets


@router.get(
    "/{ticket_id}",
    response_model=TicketRead,
)
def get_ticket_endpoint(
    ticket_id: int,
    db: Session = Depends(get_db),
) -> Ticket:

    ticket = get_ticket_by_id(
        db=db,
        ticket_id=ticket_id,
    )

    if ticket is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Ticket with ID {ticket_id} was not found.",
        )

    return ticket
