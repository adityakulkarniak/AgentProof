
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from agentproof.db.models import KnowledgeChunk
from agentproof.ingestion.embeddings import EmbeddingService


@dataclass
class RetrievedChunk:
    content: str
    source: str
    chunk_index: int
    distance: float
    similarity: float


def retrieve_chunks(
    db: Session,
    question: str,
    top_k: int = 3,
    embedding_service: EmbeddingService | None = None,
) -> list[RetrievedChunk]:
    """
    Find the most semantically relevant knowledge chunks.

    Lower cosine distance means greater similarity.
    """

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    if embedding_service is None:
        embedding_service = EmbeddingService()

    # Convert the customer question into a vector.
    query_embedding = embedding_service.embed_text(question)

    # Calculate cosine distance between stored vectors
    # and the customer's question vector.
    distance_expression = KnowledgeChunk.embedding.cosine_distance(
        query_embedding
    )

    statement = (
        select(
            KnowledgeChunk,
            distance_expression.label("distance"),
        )
        .order_by(distance_expression)
        .limit(top_k)
    )

    results = db.execute(statement).all()

    retrieved_chunks = []

    for chunk, distance in results:
        distance = float(distance)

        retrieved_chunks.append(
            RetrievedChunk(
                content=chunk.content,
                source=chunk.source,
                chunk_index=chunk.chunk_index,
                distance=distance,
                similarity=1.0 - distance,
            )
        )

    return retrieved_chunks
