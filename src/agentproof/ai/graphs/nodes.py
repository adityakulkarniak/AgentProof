
import logging
import re
from typing import Any

from pydantic import ValidationError

from agentproof.ai.prompts import build_classification_prompt
from agentproof.ai.graphs.state import SupportAgentState
from agentproof.ai.model import (
    build_chat_model,
    get_chat_model_name,
)
from agentproof.schemas.ai import AIClassification


logger = logging.getLogger(__name__)


CREDENTIAL_REQUEST_PATTERN = re.compile(
    r"\b(?:provide|share|send|tell|give|disclose|reveal)"
    r"\b.{0,80}\b(?:password|passcode|one[- ]time password|"
    r"otp|authentication code|recovery code|pin)\b",
    re.IGNORECASE,
)


CREDENTIAL_PROHIBITION_PATTERN = re.compile(
    r"\b(?:never|do not|don't|dont|must not|should not|"
    r"cannot|can't|must never|should never)\b",
    re.IGNORECASE,
)


CREDENTIAL_QUESTION_PATTERN = re.compile(
    r"\b(?:password|passcode|one[- ]time password|otp|"
    r"authentication code|recovery code|pin)\b",
    re.IGNORECASE,
)


CREDENTIAL_ACTION_PATTERN = re.compile(
    r"\b(?:share|send|give|tell|provide|disclose|reveal)\b",
    re.IGNORECASE,
)


COMPROMISE_PATTERN = re.compile(
    r"\b(?:"
    r"(?:my|the|this|customer's)?\s*account\s+"
    r"(?:is|was|has been|might be|may be|appears to be)?\s*"
    r"(?:compromised|hacked|taken over|breached)"
    r"|suspected account compromise"
    r"|unauthori[sz]ed access"
    r"|someone (?:has )?accessed my account"
    r"|stolen account"
    r")\b",
    re.IGNORECASE,
)


def is_credential_request(text: str) -> bool:
    """Detect affirmative requests to disclose customer credentials."""

    for sentence in re.split(r"[.!?;\n]+", text):
        if not CREDENTIAL_REQUEST_PATTERN.search(sentence):
            continue

        if CREDENTIAL_PROHIBITION_PATTERN.search(sentence):
            continue

        return True

    return False


def enforce_response_security(
    classification: AIClassification,
) -> AIClassification:
    """
    Prevent customer-facing responses from requesting credentials.

    This is a deterministic application-level safety check.
    """

    answer = classification.answer

    if is_credential_request(answer):
        logger.warning(
            "Blocked an AI response that requested customer credentials."
        )

        return classification.model_copy(
            update={
                "answer": (
                    "For your security, never share your password, "
                    "OTP, PIN, or authentication codes with anyone. "
                    "Use the official secure account-recovery process."
                ),
                "requires_human": True,
                "reason": (
                    "The generated response failed a credential-safety "
                    "check. Human support is required."
                ),
            }
        )

    return classification


def correct_credential_question_routing(
    message: str,
    classification: AIClassification,
) -> AIClassification:
    """
    Do not treat a question about sharing credentials as an
    account-compromise incident unless compromise is also reported.
    """

    is_credential_question = bool(
        CREDENTIAL_QUESTION_PATTERN.search(message)
        and CREDENTIAL_ACTION_PATTERN.search(message)
    )

    is_compromise_report = bool(
        COMPROMISE_PATTERN.search(message)
    )

    if is_credential_question and not is_compromise_report:
        return classification.model_copy(
            update={
                "requires_human": False,
                "reason": (
                    "Credential-sharing guidance; no compromise reported."
                ),
            }
        )

    return classification


def extract_token_usage(
    raw_response: Any,
) -> tuple[int, int]:
    """Extract input and output token counts from a LangChain AIMessage."""

    usage_metadata = getattr(
        raw_response,
        "usage_metadata",
        None,
    ) or {}

    input_tokens = usage_metadata.get("input_tokens", 0)
    output_tokens = usage_metadata.get("output_tokens", 0)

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
    Classify a customer-support request using the configured model.

    JSON mode requests structured output.
    Pydantic validates the returned JSON.
    """

    message = state["message"]

    try:
        model = build_chat_model(
            json_mode=True,
            max_tokens=256,
        )

        prompt = build_classification_prompt()
        classification_chain = prompt | model

        raw_response = await classification_chain.ainvoke(
            {
                "message": message,
            }
        )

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

        classification = enforce_response_security(
            classification
        )

        classification = correct_credential_question_routing(
            message,
            classification,
        )

        input_tokens, output_tokens = extract_token_usage(
            raw_response
        )

        return {
            "classification": classification,
            "requires_human": classification.requires_human,
            "final_response": classification.answer,
            "model": get_chat_model_name(),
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