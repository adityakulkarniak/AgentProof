
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class AIClassification(BaseModel):
    """Structured AI-generated assessment of a support request."""

    answer: str = Field(
        min_length=1,
        max_length=2000,
    )

    intent: Literal[
        "login_issue",
        "billing_issue",
        "technical_issue",
        "account_security",
        "general_question",
        "unknown",
    ]

    priority: Literal[
        "low",
        "normal",
        "high",
        "urgent",
    ]

    requires_human: bool

    reason: str = Field(
        min_length=1,
        max_length=500,
    )


class AIChatRequest(BaseModel):
    """Incoming customer support chat request."""

    message: str = Field(
        min_length=1,
        max_length=4000,
    )


class AIUsage(BaseModel):
    """Token usage information returned by the AI model."""

    input_tokens: int
    output_tokens: int


class AIChatSource(BaseModel):
    """A knowledge-base chunk used to generate an answer."""

    source: str
    chunk_index: int
    similarity: float


class AIChatResponse(BaseModel):
    """Public response returned by the AgentProof AI endpoint."""

    answer: str

    classification: AIClassification

    model: str

    usage: AIUsage

    sources: list[AIChatSource] = Field(
        default_factory=list,
    )

    rag_used: bool = False

    escalation_id: int | None = None

    requires_human: bool = False


class EscalationRead(BaseModel):
    """Human-support escalation returned by the API."""

    model_config = ConfigDict(
        from_attributes=True,
    )

    id: int

    ticket_id: int | None

    customer_message: str

    reason: str

    status: Literal[
        "pending",
        "in_progress",
        "resolved",
    ]

    created_at: datetime

    updated_at: datetime


class EscalationStatusUpdate(BaseModel):
    """Allowed status updates for a human-support escalation."""

    status: Literal[
        "pending",
        "in_progress",
        "resolved",
    ]
