
from typing import Literal

from langgraph.graph import END, START, StateGraph

from agentproof.ai.graphs.nodes import classify_request
from agentproof.ai.graphs.state import SupportAgentState
from agentproof.ai.graphs.ticket_nodes import (
    detect_ticket_reference,
    format_ticket_response,
    investigate_ticket,
)


def route_after_ticket_detection(
    state: SupportAgentState,
) -> Literal["investigate_ticket", "end"]:
    """
    Decide whether the graph should investigate a ticket.
    """

    if state.get("ticket_id") is not None:
        return "investigate_ticket"

    return "end"


def build_support_graph():
    graph_builder = StateGraph(SupportAgentState)

    # Register workflow nodes.
    graph_builder.add_node("classify_request", classify_request)
    graph_builder.add_node(
        "detect_ticket_reference",
        detect_ticket_reference,
    )
    graph_builder.add_node(
        "investigate_ticket",
        investigate_ticket,
    )
    graph_builder.add_node(
        "format_ticket_response",
        format_ticket_response,
    )

    # Define the workflow entry point.
    graph_builder.add_edge(START, "classify_request")

    # Detect whether the customer supplied a ticket ID.
    graph_builder.add_edge(
        "classify_request",
        "detect_ticket_reference",
    )

    # Route based on the detected ticket ID.
    graph_builder.add_conditional_edges(
        "detect_ticket_reference",
        route_after_ticket_detection,
        {
            "investigate_ticket": "investigate_ticket",
            "end": END,
        },
    )

    # Retrieve the ticket and format its response.
    graph_builder.add_edge(
        "investigate_ticket",
        "format_ticket_response",
    )
    graph_builder.add_edge("format_ticket_response", END)

    return graph_builder.compile()
