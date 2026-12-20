from pydantic import ValidationError

from agentproof.ai.client import OllamaClient
from agentproof.ai.prompts import build_chat_messages
from agentproof.schemas.ai import (
    AIChatResponse,
    AIClassification,
    AIUsage,
)


class AIService:
    """
    Application service responsible for AI customer-support responses.
    """

    def __init__(self) -> None:
        self.client = OllamaClient()

    async def generate_response(
        self,
        message: str,
    ) -> AIChatResponse:
        """
        Generate a structured customer-support response.
        """

        messages = build_chat_messages(message)

        format_schema = AIClassification.model_json_schema()

        result = await self.client.chat(
            messages,
            format_schema=format_schema,
        )

        try:
            answer = result["message"]["content"]

            classification = AIClassification.model_validate_json(
                answer
            )

            model = result["model"]
            input_tokens = result["prompt_eval_count"]
            output_tokens = result["eval_count"]

        except (KeyError, TypeError, ValidationError) as exc:
            raise RuntimeError(
                "Ollama returned an invalid structured response."
            ) from exc

        return AIChatResponse(
            answer=classification.answer,
            classification=classification,
            model=model,
            usage=AIUsage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            ),
        )