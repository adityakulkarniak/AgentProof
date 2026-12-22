import inspect
import logging
import time

from typing import Any, Callable


logger = logging.getLogger(__name__)


def timed_node(
    node_name: str,
    node_function: Callable,
):
    """
    Wrap a LangGraph node and log its execution duration.

    Does not log the node's input or output content.
    """

    async def wrapper(state: dict[str, Any]):

        started_at = time.perf_counter()

        try:
            result = node_function(state)

            if inspect.isawaitable(result):
                result = await result

            duration_ms = (
                time.perf_counter() - started_at
            ) * 1000

            logger.info(
                "LangGraph node completed",
                extra={
                    "event": "graph_node_completed",
                    "node": node_name,
                    "duration_ms": round(duration_ms, 2),
                },
            )

            return result

        except Exception as exc:

            duration_ms = (
                time.perf_counter() - started_at
            ) * 1000

            logger.exception(
                "LangGraph node failed",
                extra={
                    "event": "graph_node_failed",
                    "node": node_name,
                    "duration_ms": round(duration_ms, 2),
                    "error_type": type(exc).__name__,
                },
            )

            raise

    return wrapper