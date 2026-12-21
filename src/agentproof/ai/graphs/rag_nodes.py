
from typing import Any

from agentproof.ai.graphs.state import SupportAgentState
from agentproof.rag.service import RAGService


rag_service = RAGService()


async def answer_from_knowledge(
    state: SupportAgentState,
) -> dict[str, Any]:
    """
    Generate a customer-support answer using retrieved knowledge.

    This LangGraph node reuses the existing RAGService.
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

    return {
        "final_response": result.answer,
        "sources": sources,
        "rag_used": True,
        "requires_human": (
            state.get("requires_human", False)
            or not bool(result.evidence)
        ),
    }
