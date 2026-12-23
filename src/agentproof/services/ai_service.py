
import logging
from typing import Any

from pydantic import ValidationError

from agentproof.ai.graphs.support_graph import build_support_graph
from agentproof.observability.context import get_request_id
from agentproof.schemas.ai import (
    AIChatResponse,
    AIClassification,
    AIUsage,
)
from agentproof.services.escalation_service import create_escalation


logger = logging.getLogger(__name__)


class AIService:
    """
    Application service responsible for AI support responses.

    LangGraph manages the internal workflow.
    This service converts graph results into the public API response
    and creates a human escalation when required.
    """

    def __init__(self) -> None:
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
            # 1. Execute the LangGraph support workflow.
            result = await self.graph.ainvoke(
                initial_state,
                config=run_config,
            )

            # 2. Validate the classification.
            classification = result.get("classification")

            if classification is None:
                raise RuntimeError(
                    "The support agent did not return a classification."
                )

            if not isinstance(classification, AIClassification):
                classification = AIClassification.model_validate(
                    classification
                )

            # 3. Get the final response.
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

            # 4. Determine whether human support is required.
            requires_human = (
                result.get("requires_human", False)
                or classification.requires_human
            )

            # 5. Create an escalation when required.
            escalation_id: int | None = None

            if requires_human:
                try:
                    escalation = create_escalation(
                        customer_message=message,
                        reason=(
                            classification.reason
                            or "The request requires human support."
                        ),
                        ticket_id=result.get("ticket_id"),
                    )

                    escalation_id = escalation.id

                    final_answer = (
                        f"{final_answer}\n\n"
                        "Your request has been added to the "
                        "human support queue. "
                        f"Reference: #{escalation_id}."
                    )

                    logger.info(
                        "Human support escalation created.",
                        extra={
                            "event": "escalation_created",
                            "request_id": request_id,
                            "escalation_id": escalation_id,
                            "ticket_id": result.get("ticket_id"),
                        },
                    )

                except Exception:
                    logger.exception(
                        "Could not create human support escalation.",
                        extra={
                            "event": "escalation_creation_failed",
                            "request_id": request_id,
                        },
                    )

                    final_answer = (
                        f"{final_answer}\n\n"
                        "This issue requires human support, but "
                        "we could not add it to the support queue "
                        "automatically. Please contact support directly."
                    )

            # 6. Update the classification with the final answer.
            classification = classification.model_copy(
                update={
                    "answer": final_answer,
                    "requires_human": requires_human,
                }
            )

            # 7. Build the public API response.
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
                escalation_id=escalation_id,
            )

            # 8. Log completion.
            logger.info(
                "Support agent completed.",
                extra={
                    "event": "support_agent_completed",
                    "request_id": request_id,
                    "model": response.model,
                    "input_tokens": response.usage.input_tokens,
                    "output_tokens": response.usage.output_tokens,
                    "rag_used": response.rag_used,
                    "requires_human": response.requires_human,
                    "escalation_id": response.escalation_id,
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
                    "request_id": request_id,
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
                    "request_id": request_id,
                },
            )

            raise RuntimeError(
                "AgentProof could not generate a support response."
            ) from exc
