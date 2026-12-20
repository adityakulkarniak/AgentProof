
import json

from sqlalchemy.exc import SQLAlchemyError

from langchain_core.tools import tool

from agentproof.db.database import SessionLocal
from agentproof.services.ticket_service import get_ticket_by_id


@tool
def get_ticket(ticket_id: int) -> str:
    """Retrieve a support ticket from AgentProof PostgreSQL using its integer database ID.

    Use this tool when a customer or support agent asks to look up
    an existing ticket. The ticket_id must be the actual integer
    database ID.
    """

    if ticket_id <= 0:
        return json.dumps({
            "found": False,
            "error": "Ticket ID must be a positive integer.",
        })

    try:
        with SessionLocal() as db:
            ticket = get_ticket_by_id(db, ticket_id)

            if ticket is None:
                return json.dumps({
                    "found": False,
                    "message": f"No ticket found with ID {ticket_id}.",
                })

            ticket_data = {
                "id": ticket.id,
                "title": ticket.title,
                "description": ticket.description,
                "status": ticket.status,
                "priority": ticket.priority,
                "created_at": ticket.created_at.isoformat(),
                "updated_at": ticket.updated_at.isoformat(),
            }

            return json.dumps({
                "found": True,
                "ticket": ticket_data,
            }, ensure_ascii=False)

    except SQLAlchemyError:
        return json.dumps({
            "found": False,
            "error": "The ticket database lookup failed.",
        })
