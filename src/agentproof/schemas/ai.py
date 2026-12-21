from typing import Literal

from pydantic import BaseModel, Field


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
    message: str = Field(
        min_length=1,
        max_length=4000,
    )


class AIUsage(BaseModel):
    input_tokens: int
    output_tokens: int


class AIChatSource(BaseModel):
    """A knowledge-base chunk used to generate an answer."""

    source: str
    chunk_index: int
    similarity: float


class AIChatResponse(BaseModel):
    answer: str
    classification: AIClassification
    model: str
    usage: AIUsage

    sources: list[AIChatSource] = Field(
        default_factory=list,
    )

    rag_used: bool = False