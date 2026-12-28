from typing import Any

from agentproof.ai.graphs.state import SupportAgentState
from agentproof.rag.service import RAGService


rag_service = RAGService()


async def answer_from_knowledge(
    state: SupportAgentState,
) -> dict[str, Any]:
    """
    Generate a support answer using retrieved knowledge.

    Add RAG model token usage to classification usage.
    Preserve escalation decisions made by either stage.
    """

    result = await rag_service.answer_question(
        question=state["message"],
        top_k=3,
    )

    sources = [
        {
            "source": chunk.source,
            "chunk_index": chunk.chunk_index,
            "similarity": chunk.similarity,
        }
        for chunk in result.evidence
    ]

    requires_human = (
        state.get("requires_human", False)
        or result.requires_human
    )

    return {
        "final_response": result.answer,
        "sources": sources,
        "rag_used": True,
        "requires_human": requires_human,
        "input_tokens": (
            state.get("input_tokens", 0)
            + result.input_tokens
        ),
        "output_tokens": (
            state.get("output_tokens", 0)
            + result.output_tokens
        ),
    }