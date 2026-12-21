
import logging
from typing import Any

from pydantic import ValidationError

from agentproof.ai.graphs.support_graph import build_support_graph
from agentproof.schemas.ai import (
    AIChatResponse,
    AIClassification,
    AIUsage,
)

logger = logging.getLogger(__name__)


class AIService:
    """
    Application service responsible for AI customer-support responses.

    LangGraph manages the internal support-agent workflow.
    AIService converts the graph result into our public API schema.
    """

    def __init__(self) -> None:
        # Build the graph once when the service is initialized.
        self.graph = build_support_graph()

    async def generate_response(self, message: str) -> AIChatResponse:
        """
        Run the support-agent graph and return a validated API response.
        """

        initial_state: dict[str, Any] = {
            "message": message,
            "classification": None,
            "ticket_id": None,
            "ticket_data": None,
            "requires_human": False,
            "final_response": None,
            "model": None,
            "input_tokens": 0,
            "output_tokens": 0,
            "error": None,
        }

        try:
            # Execute the complete LangGraph workflow.
            result = await self.graph.ainvoke(initial_state)

            # Retrieve and validate the model classification.
            classification = result.get("classification")

            if classification is None:
                raise RuntimeError(
                    "The support agent did not return a classification."
                )

            if not isinstance(classification, AIClassification):
                classification = AIClassification.model_validate(
                    classification
                )

            # Prefer the graph's final response.
            # This may contain a database-backed ticket summary.
            final_answer = (
                result.get("final_response")
                or classification.answer
            )

            if (
                not isinstance(final_answer, str)
                or not final_answer.strip()
            ):
                raise RuntimeError(
                    "The support agent returned an empty response."
                )

            # Keep the classification answer consistent with the
            # final customer-facing response.
            classification = classification.model_copy(
                update={"answer": final_answer}
            )

            # Build the public API response.
            return AIChatResponse(
                answer=final_answer,
                classification=classification,
                model=result.get("model") or "unknown",
                usage=AIUsage(
                    input_tokens=result.get("input_tokens", 0),
                    output_tokens=result.get("output_tokens", 0),
                ),
            )

        except (ValidationError, KeyError, TypeError) as exc:
            logger.exception(
                "Invalid response returned by the AgentProof graph."
            )
            raise RuntimeError(
                "The support agent returned an invalid response."
            ) from exc

        except Exception as exc:
            logger.exception(
                "AgentProof support-agent execution failed."
            )
            raise RuntimeError(
                "AgentProof could not generate a support response."
            ) from exc
