
from sqlalchemy import select

from agentproof.db.database import SessionLocal
from agentproof.db.models import Escalation


def create_escalation(
    customer_message: str,
    reason: str,
    ticket_id: int | None = None,
) -> Escalation:
    with SessionLocal() as db:
        escalation = Escalation(
            customer_message=customer_message,
            reason=reason,
            ticket_id=ticket_id,
            status="pending",
        )

        db.add(escalation)
        db.commit()
        db.refresh(escalation)

        return escalation


def get_escalations(
    limit: int = 50,
) -> list[Escalation]:
    with SessionLocal() as db:
        statement = (
            select(Escalation)
            .order_by(Escalation.created_at.desc())
            .limit(limit)
        )

        return list(db.scalars(statement).all())


def update_escalation_status(
    escalation_id: int,
    status: str,
) -> Escalation | None:
    with SessionLocal() as db:
        escalation = db.get(Escalation, escalation_id)

        if escalation is None:
            return None

        escalation.status = status

        db.commit()
        db.refresh(escalation)

        return escalation
