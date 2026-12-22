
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
    Application service responsible for AI support responses.

    LangGraph manages the internal workflow.
    This service converts graph results into the public API response.
    """

    def __init__(self) -> None:
        self.graph = build_support_graph()

    async def generate_response(self, message: str) -> AIChatResponse:
        """Execute the support workflow and return its result."""

        initial_state: dict[str, Any] = {
            "message": message,
            "classification": None,
            "ticket_id": None,
            "ticket_data": None,
            "sources": [],
            "rag_used": False,
            "requires_human": False,
            "final_response": None,
            "model": None,
            "input_tokens": 0,
            "output_tokens": 0,
            "error": None,
        }

        try:
            result = await self.graph.ainvoke(initial_state)

            classification = result.get("classification")

            if classification is None:
                raise RuntimeError(
                    "The support agent did not return a classification."
                )

            if not isinstance(classification, AIClassification):
                classification = AIClassification.model_validate(
                    classification
                )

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

            requires_human = (
                result.get("requires_human", False)
                or classification.requires_human
            )

            classification = classification.model_copy(
                update={
                    "answer": final_answer,
                    "requires_human": requires_human,
                }
            )

            return AIChatResponse(
                answer=final_answer,
                classification=classification,
                model=result.get("model") or "unknown",
                usage=AIUsage(
                    input_tokens=result.get("input_tokens", 0),
                    output_tokens=result.get("output_tokens", 0),
                ),
                sources=result.get("sources") or [],
                rag_used=result.get("rag_used", False),
                requires_human=requires_human,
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
