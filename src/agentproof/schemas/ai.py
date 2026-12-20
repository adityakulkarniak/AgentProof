from typing import Literal

from pydantic import BaseModel, Field


class AIClassification(BaseModel):
    answer: str = Field(
    min_length=1,
    max_length=2000,
    )
    """
    Structured AI-generated assessment of a support request.
    """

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


class AIChatResponse(BaseModel):
    answer: str
    classification: AIClassification
    model: str
    usage: AIUsage