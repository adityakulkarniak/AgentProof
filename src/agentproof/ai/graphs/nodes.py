
import logging
import re
from typing import Any

from langchain_ollama import ChatOllama
from pydantic import ValidationError

from agentproof.ai.prompts import build_classification_prompt
from agentproof.ai.graphs.state import SupportAgentState
from agentproof.config import settings
from agentproof.schemas.ai import AIClassification


logger = logging.getLogger(__name__)


CREDENTIAL_REQUEST_PATTERN = re.compile(
    r"\b(?:provide|share|send|tell|give|disclose|reveal)"
    r"\b.{0,80}\b(?:password|passcode|one[- ]time password|"
    r"otp|authentication code|recovery code|pin)\b",
    re.IGNORECASE,
)


def enforce_response_security(
    classification: AIClassification,
) -> AIClassification:
    """
    Prevent customer-facing responses from requesting credentials.

    This is a deterministic application-level safety check.
    It does not depend on the LLM following its prompt.
    """

    answer = classification.answer

    if CREDENTIAL_REQUEST_PATTERN.search(answer):
        logger.warning(
            "Blocked an AI response that requested customer credentials."
        )

        return classification.model_copy(
            update={
                "answer": (
                    "For your security, never share your password, "
                    "OTP, PIN, or authentication codes with anyone. "
                    "Please use the official secure password-reset "
                    "process. Our support team may need to investigate "
                    "your account access issue."
                ),
                "requires_human": True,
                "reason": (
                    "The generated response failed a credential-safety "
                    "check. Human support is required."
                ),
            }
        )

    return classification


def extract_token_usage(
    raw_response: Any,
) -> tuple[int, int]:
    """
    Extract input and output token counts from a LangChain AIMessage.
    """

    usage_metadata = getattr(
        raw_response,
        "usage_metadata",
        None,
    ) or {}

    input_tokens = usage_metadata.get(
        "input_tokens",
        0,
    )

    output_tokens = usage_metadata.get(
        "output_tokens",
        0,
    )

    response_metadata = getattr(
        raw_response,
        "response_metadata",
        None,
    ) or {}

    if not input_tokens:
        input_tokens = response_metadata.get(
            "prompt_eval_count",
            0,
        )

    if not output_tokens:
        output_tokens = response_metadata.get(
            "eval_count",
            0,
        )

    return int(input_tokens), int(output_tokens)


async def classify_request(
    state: SupportAgentState,
) -> dict[str, Any]:
    """
    Classify a customer-support request using LangChain and Ollama.

    This function is a LangGraph node.

    Ollama JSON mode requests JSON output.
    Pydantic validates the returned JSON against AIClassification.
    """

    message = state["message"]

    try:
        model = ChatOllama(
            model=settings.ollama_model,
            base_url=settings.ollama_base_url,
            temperature=0,
            num_predict=512,
            format="json",
        )

        prompt = build_classification_prompt()

        classification_chain = prompt | model

        raw_response = await classification_chain.ainvoke(
            {
                "message": message,
            }
        )

        # JSON mode does not replace application-level validation.
        # We still need to validate the model's actual response.
        if not isinstance(raw_response.content, str):
            raise RuntimeError(
                "The model returned an unsupported response format."
            )

        if not raw_response.content.strip():
            raise RuntimeError(
                "The model returned an empty classification response."
            )

        classification = AIClassification.model_validate_json(
            raw_response.content
        )

        # Apply deterministic credential-safety checks.
        classification = enforce_response_security(
            classification
        )

        input_tokens, output_tokens = extract_token_usage(
            raw_response
        )

        return {
            "classification": classification,
            "requires_human": classification.requires_human,
            "final_response": classification.answer,
            "model": settings.ollama_model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "error": None,
        }

    except (ValidationError, ValueError, RuntimeError):
        logger.exception(
            "AgentProof request classification failed."
        )
        raise

    except Exception as exc:
        logger.exception(
            "Unexpected error during request classification."
        )

        raise RuntimeError(
            "AgentProof could not classify the support request."
        ) from exc
