
import logging
import os

from agentproof.config import Settings


logger = logging.getLogger(__name__)

LANGSMITH_ENV_VARS = (
    "LANGSMITH_API_KEY",
    "LANGSMITH_ENDPOINT",
    "LANGSMITH_PROJECT",
)


def _disable_langsmith() -> None:
    """Disable tracing and remove stale LangSmith configuration."""

    os.environ["LANGSMITH_TRACING"] = "false"

    for variable in LANGSMITH_ENV_VARS:
        os.environ.pop(variable, None)


def configure_langsmith(settings: Settings) -> None:
    """
    Configure optional LangSmith tracing.

    Local application observability does not depend on LangSmith.
    Tracing remains disabled unless explicitly enabled with an API key.
    """

    if not settings.langsmith_enabled:
        _disable_langsmith()

        logger.info(
            "LangSmith tracing disabled",
            extra={"event": "langsmith_disabled"},
        )
        return

    api_key = None

    if settings.langsmith_api_key:
        api_key = settings.langsmith_api_key.get_secret_value()

    if not api_key or not api_key.strip():
        _disable_langsmith()

        logger.warning(
            "LangSmith enabled without a valid API key. "
            "Tracing remains disabled.",
            extra={"event": "langsmith_missing_api_key"},
        )
        return

    os.environ["LANGSMITH_API_KEY"] = api_key
    os.environ["LANGSMITH_ENDPOINT"] = settings.langsmith_endpoint
    os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
    os.environ["LANGSMITH_TRACING"] = "true"

    logger.info(
        "LangSmith tracing configured",
        extra={"event": "langsmith_enabled"},
    )
