import logging
import os


logger = logging.getLogger(__name__)


def configure_langsmith(settings) -> None:
    """
    Configure LangSmith tracing using application settings.

    Tracing is disabled unless explicitly enabled and an API key
    is supplied.
    """

    if not settings.langsmith_enabled:
        os.environ["LANGSMITH_TRACING"] = "false"

        logger.info(
            "LangSmith tracing disabled",
            extra={"event": "langsmith_disabled"},
        )
        return

    api_key = None

    if settings.langsmith_api_key:
        api_key = settings.langsmith_api_key.get_secret_value()

    if not api_key:
        os.environ["LANGSMITH_TRACING"] = "false"

        logger.warning(
            "LangSmith enabled but API key is missing. "
            "Tracing remains disabled.",
            extra={"event": "langsmith_missing_api_key"},
        )
        return

    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_API_KEY"] = api_key
    os.environ["LANGSMITH_ENDPOINT"] = (
        settings.langsmith_endpoint
    )
    os.environ["LANGSMITH_PROJECT"] = (
        settings.langsmith_project
    )

    logger.info(
        "LangSmith tracing configured",
        extra={
            "event": "langsmith_enabled",
        },
    )