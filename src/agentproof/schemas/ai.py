from pydantic import BaseModel, Field


class AIChatRequest(BaseModel):
    """
    Data required to send a message to the AI assistant.
    """

    message: str = Field(
        min_length=1,
        max_length=4000,
    )


class AIUsage(BaseModel):
    """
    Token usage returned by the model.
    """

    input_tokens: int
    output_tokens: int


class AIChatResponse(BaseModel):
    """
    Response returned by the AgentProof AI endpoint.
    """

    answer: str
    model: str
    usage: AIUsage