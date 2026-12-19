from agentproof.ai.client import OllamaClient
from agentproof.schemas.ai import AIChatResponse, AIUsage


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
        Generate a response to a customer-support message.
        """

        messages = [
            {
                "role": "system",
                "content": (
                    "You are AgentProof, an AI customer support assistant. "
                    "Be helpful, clear, professional, and honest. "
                    "Do not invent account information or claim to have "
                    "performed actions you have not actually performed. "
                    "If information is missing, ask the customer for it."
                ),
            },
            {
                "role": "user",
                "content": message,
            },
        ]

        result = await self.client.chat(messages)

        try:
            answer = result["message"]["content"]
            model = result["model"]
            input_tokens = result["prompt_eval_count"]
            output_tokens = result["eval_count"]

        except (KeyError, TypeError) as exc:
            raise RuntimeError(
                "Ollama returned an unexpected response format."
            ) from exc

        return AIChatResponse(
            answer=answer,
            model=model,
            usage=AIUsage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            ),
        )