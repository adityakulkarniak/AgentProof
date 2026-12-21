
from typing import Any, TypedDict

from agentproof.schemas.ai import AIClassification


class SupportAgentState(TypedDict):
    """
    Shared state for the AgentProof customer-support agent.

    Every LangGraph node reads information from this state
    and returns updates to it.
    """

    # Original customer request
    message: str

    # AI-generated classification
    classification: AIClassification | None

    # Ticket investigation information
    ticket_id: int | None
    ticket_data: dict[str, Any] | None

    # Human escalation decision
    requires_human: bool

    # Final customer-facing response
    final_response: str | None

    # Model and token usage information
    model: str | None
    input_tokens: int
    output_tokens: int

    # Internal workflow error
    error: str | None
