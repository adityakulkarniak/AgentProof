from fastapi import APIRouter, HTTPException

from agentproof.schemas.ai import AIChatRequest, AIChatResponse
from agentproof.services.ai_service import AIService


router = APIRouter(
    prefix="/ai",
    tags=["AI"],
)


ai_service = AIService()


@router.post(
    "/chat",
    response_model=AIChatResponse,
)
async def chat_with_ai(
    request: AIChatRequest,
) -> AIChatResponse:
    """
    Generate an AI response to a customer-support message.
    """

    try:
        return await ai_service.generate_response(
            request.message
        )

    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc