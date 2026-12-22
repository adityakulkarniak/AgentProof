import json
import logging
import os

from datetime import datetime, timezone

from agentproof.observability.context import get_request_id


class JsonFormatter(logging.Formatter):
    """
    Format application logs as structured JSON.
    """

    EXTRA_FIELDS = (
        "event",
        "method",
        "path",
        "status_code",
        "duration_ms",
        "node",
        "model",
        "input_tokens",
        "output_tokens",
        "rag_used",
        "requires_human",
        "sources_count",
        "error_type",
    )

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": get_request_id(),
        }

        for field in self.EXTRA_FIELDS:
            value = getattr(record, field, None)

            if value is not None:
                payload[field] = value

        if record.exc_info:
            payload["exception"] = self.formatException(
                record.exc_info
            )

        return json.dumps(payload, default=str)


def configure_logging() -> None:
    """
    Configure one JSON-formatted console handler for the application.
    """

    log_level = os.getenv("LOG_LEVEL", "INFO").upper()

    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)

    # Avoid duplicate handlers during application reloads.
    root_logger.handlers.clear()

    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())

    root_logger.addHandler(handler)

    logging.getLogger("uvicorn.access").setLevel(
        logging.WARNING
    )