import logging
import time

from uuid import UUID, uuid4

from agentproof.observability.context import (
    reset_request_id,
    set_request_id,
)


logger = logging.getLogger(__name__)


class RequestContextMiddleware:
    """
    ASGI middleware for request IDs and HTTP request timing.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):

        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers", []))

        incoming_id = headers.get(b"x-request-id")

        request_id = None

        if incoming_id:
            try:
                request_id = str(
                    UUID(incoming_id.decode("ascii"))
                )
            except (ValueError, UnicodeDecodeError):
                request_id = None

        if request_id is None:
            request_id = str(uuid4())

        token = set_request_id(request_id)

        started_at = time.perf_counter()
        status_code = 500

        method = scope.get("method", "UNKNOWN")
        path = scope.get("path", "")

        logger.info(
            "HTTP request started",
            extra={
                "event": "http_request_started",
                "method": method,
                "path": path,
            },
        )

        async def send_with_request_id(message):

            nonlocal status_code

            if message["type"] == "http.response.start":

                status_code = message["status"]

                response_headers = list(
                    message.get("headers", [])
                )

                response_headers.append(
                    (
                        b"x-request-id",
                        request_id.encode("ascii"),
                    )
                )

                message = {
                    **message,
                    "headers": response_headers,
                }

            await send(message)

        try:
            await self.app(
                scope,
                receive,
                send_with_request_id,
            )

        except Exception as exc:
            logger.exception(
                "HTTP request failed",
                extra={
                    "event": "http_request_failed",
                    "method": method,
                    "path": path,
                    "error_type": type(exc).__name__,
                },
            )
            raise

        finally:
            duration_ms = (
                time.perf_counter() - started_at
            ) * 1000

            logger.info(
                "HTTP request completed",
                extra={
                    "event": "http_request_completed",
                    "method": method,
                    "path": path,
                    "status_code": status_code,
                    "duration_ms": round(duration_ms, 2),
                },
            )

            reset_request_id(token)