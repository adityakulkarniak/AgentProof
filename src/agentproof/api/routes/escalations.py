
from fastapi import APIRouter, HTTPException, Query

from agentproof.schemas.ai import (
    EscalationRead,
    EscalationStatusUpdate,
)
from agentproof.services.escalation_service import (
    get_escalations,
    update_escalation_status,
)


router = APIRouter(
    prefix="/escalations",
    tags=["Escalations"],
)


@router.get(
    "",
    response_model=list[EscalationRead],
)
def list_escalations(
    limit: int = Query(default=50, ge=1, le=100),
):
    return get_escalations(limit=limit)


@router.patch(
    "/{escalation_id}/status",
    response_model=EscalationRead,
)
def change_escalation_status(
    escalation_id: int,
    request: EscalationStatusUpdate,
):
    escalation = update_escalation_status(
        escalation_id=escalation_id,
        status=request.status,
    )

    if escalation is None:
        raise HTTPException(
            status_code=404,
            detail="Escalation not found.",
        )

    return escalation
