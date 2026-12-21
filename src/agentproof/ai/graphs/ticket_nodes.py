
import json
import logging
import re
from typing import Any

from agentproof.ai.graphs.state import SupportAgentState
from agentproof.ai.tools.ticket_tools import get_ticket


logger = logging.getLogger(__name__)


TICKET_ID_PATTERN = re.compile(
    r"\bticket"
    r"(?:\s+(?:id|number|no\.?))?"
    r"(?:\s+is)?"
    r"\s*(?:[:#-]\s*)?"
    r"(\d+)\b",
    re.IGNORECASE,
)


def detect_ticket_reference(
    state: SupportAgentState,
) -> dict[str, Any]:
    """
    Extract one explicitly mentioned positive integer ticket ID.
    """

    message = state["message"]

    matches = {
        int(match.group(1))
        for match in TICKET_ID_PATTERN.finditer(message)
    }

    if len(matches) != 1:
        return {"ticket_id": None}

    ticket_id = matches.pop()

    if ticket_id <= 0:
        return {"ticket_id": None}

    return {"ticket_id": ticket_id}


async def investigate_ticket(
    state: SupportAgentState,
) -> dict[str, Any]:
    """
    Retrieve ticket information using the PostgreSQL-backed tool.
    """

    ticket_id = state.get("ticket_id")

    if ticket_id is None:
        return {"ticket_data": None}

    try:
        tool_result = await get_ticket.ainvoke(
            {"ticket_id": ticket_id}
        )

        ticket_data = json.loads(tool_result)

        if not isinstance(ticket_data, dict):
            raise ValueError("Ticket tool returned an invalid result.")

        return {
            "ticket_data": ticket_data,
            "error": None,
        }

    except Exception:
        logger.exception(
            "Ticket investigation failed for ticket ID %s.",
            ticket_id,
        )

        return {
            "ticket_data": {
                "found": False,
                "error": "Ticket investigation failed.",
            },
            "error": "Ticket investigation failed.",
        }


def format_ticket_response(
    state: SupportAgentState,
) -> dict[str, Any]:
    """
    Format the database result and reconcile classification metadata.

    The database is authoritative for ticket facts.
    """

    ticket_data = state.get("ticket_data")
    classification = state.get("classification")

    # Default to a safe response if the tool result is invalid.
    requires_human = False
    reason = "Ticket information could not be verified."
    response = (
        "I could not retrieve the ticket information. "
        "Please try again."
    )

    if not isinstance(ticket_data, dict):
        requires_human = True
        reason = "The ticket investigation returned invalid data."

    elif ticket_data.get("error"):
        requires_human = True
        reason = "The ticket investigation encountered an error."
        response = (
            "I encountered a problem while investigating your "
            "ticket. Please try again or contact human support."
        )

    elif not ticket_data.get("found"):
        reason = "No ticket matching the supplied ID was found."
        response = ticket_data.get(
            "message",
            "I could not find a ticket with that ID. "
            "Please check the ticket ID.",
        )

    else:
        ticket = ticket_data.get("ticket")

        if not isinstance(ticket, dict):
            requires_human = True
            reason = "The ticket lookup returned incomplete information."
            response = (
                "The ticket lookup returned incomplete information. "
                "Please contact human support."
            )
        else:
            response = (
                "I found your ticket.\n\n"
                f"Ticket ID: {ticket.get('id', 'Not available')}\n"
                f"Title: {ticket.get('title', 'Not available')}\n"
                f"Status: {ticket.get('status', 'Not available')}\n"
                f"Priority: {ticket.get('priority', 'Not available')}"
            )

            reason = (
                "The ticket was successfully retrieved from the "
                "database. No human intervention is required for "
                "this read-only lookup."
            )

    result: dict[str, Any] = {
        "final_response": response,
        "requires_human": requires_human,
    }

    # Keep classification metadata consistent with the final result.
    if classification is not None:
        result["classification"] = classification.model_copy(
            update={
                "answer": response,
                "requires_human": requires_human,
                "reason": reason,
            }
        )

    return result
