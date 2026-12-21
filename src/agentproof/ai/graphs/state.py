from typing import Any, TypedDict

from agentproof.schemas.ai import AIClassification


class SupportAgentState(TypedDict):
    """Shared state for the AgentProof support workflow."""

    # Original customer request
    message: str

    # AI-generated classification
    classification: AIClassification | None

    # Ticket investigation
    ticket_id: int | None
    ticket_data: dict[str, Any] | None

    # RAG results
    sources: list[dict[str, Any]]
    rag_used: bool

    # Human escalation
    requires_human: bool

    # Final customer-facing response
    final_response: str | None

    # Model and token usage
    model: str | None
    input_tokens: int
    output_tokens: int

    # Internal workflow error
    error: str | None