from typing import Literal

from langgraph.graph import END, START, StateGraph

from agentproof.ai.graphs.nodes import classify_request
from agentproof.ai.graphs.rag_nodes import answer_from_knowledge
from agentproof.ai.graphs.state import SupportAgentState
from agentproof.ai.graphs.ticket_nodes import (
    detect_ticket_reference,
    format_ticket_response,
    investigate_ticket,
)
from agentproof.observability.timing import timed_node


def route_after_ticket_detection(
    state: SupportAgentState,
) -> Literal["investigate_ticket", "answer_from_knowledge"]:
    """
    Route ticket-reference requests to ticket investigation.
    Route all other requests to knowledge-based answering.
    """

    if state.get("ticket_id") is not None:
        return "investigate_ticket"

    return "answer_from_knowledge"


def build_support_graph():

    graph_builder = StateGraph(SupportAgentState)

    # Register instrumented nodes.
    graph_builder.add_node(
        "classify_request",
        timed_node("classify_request", classify_request),
    )

    graph_builder.add_node(
        "detect_ticket_reference",
        timed_node(
            "detect_ticket_reference",
            detect_ticket_reference,
        ),
    )

    graph_builder.add_node(
        "investigate_ticket",
        timed_node(
            "investigate_ticket",
            investigate_ticket,
        ),
    )

    graph_builder.add_node(
        "format_ticket_response",
        timed_node(
            "format_ticket_response",
            format_ticket_response,
        ),
    )

    graph_builder.add_node(
        "answer_from_knowledge",
        timed_node(
            "answer_from_knowledge",
            answer_from_knowledge,
        ),
    )

    graph_builder.add_edge(START, "classify_request")

    graph_builder.add_edge(
        "classify_request",
        "detect_ticket_reference",
    )

    graph_builder.add_conditional_edges(
        "detect_ticket_reference",
        route_after_ticket_detection,
        {
            "investigate_ticket": "investigate_ticket",
            "answer_from_knowledge": "answer_from_knowledge",
        },
    )

    graph_builder.add_edge(
        "investigate_ticket",
        "format_ticket_response",
    )

    graph_builder.add_edge(
        "format_ticket_response",
        END,
    )

    graph_builder.add_edge(
        "answer_from_knowledge",
        END,
    )

    return graph_builder.compile()