import logging

from typing import Any

from pydantic import ValidationError

from agentproof.ai.graphs.support_graph import build_support_graph
from agentproof.config import settings
from agentproof.observability.context import get_request_id
from agentproof.observability.langsmith import configure_langsmith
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

        configure_langsmith(settings)

        self.graph = build_support_graph()

    async def generate_response(
        self,
        message: str,
    ) -> AIChatResponse:

        request_id = get_request_id()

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

        run_config = {
            "run_name": "agentproof_support_request",
            "tags": [
                "agentproof",
                "support-agent",
            ],
            "metadata": {
                "request_id": request_id,
                "service": "agentproof",
            },
        }

        try:

            result = await self.graph.ainvoke(
                initial_state,
                config=run_config,
            )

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

            response = AIChatResponse(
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

            logger.info(
                "Support agent completed",
                extra={
                    "event": "support_agent_completed",
                    "model": response.model,
                    "input_tokens": response.usage.input_tokens,
                    "output_tokens": response.usage.output_tokens,
                    "rag_used": response.rag_used,
                    "requires_human": response.requires_human,
                    "sources_count": len(response.sources),
                },
            )

            return response

        except (ValidationError, KeyError, TypeError) as exc:

            logger.exception(
                "Invalid response returned by the AgentProof graph.",
                extra={
                    "event": "support_agent_invalid_response",
                    "error_type": type(exc).__name__,
                },
            )

            raise RuntimeError(
                "The support agent returned an invalid response."
            ) from exc

        except Exception as exc:

            logger.exception(
                "AgentProof support-agent execution failed.",
                extra={
                    "event": "support_agent_failed",
                    "error_type": type(exc).__name__,
                },
            )

            raise RuntimeError(
                "AgentProof could not generate a support response."
            ) from exc