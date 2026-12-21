
from pathlib import Path

from sqlalchemy import delete
from sqlalchemy.orm import Session

from agentproof.db.models import KnowledgeChunk
from agentproof.ingestion.chunking import chunk_document
from agentproof.ingestion.embeddings import EmbeddingService


def ingest_knowledge_base(
    db: Session,
    knowledge_dir: str | Path,
    embedding_service: EmbeddingService | None = None,
) -> int:
    """
    Read Markdown documents, generate embeddings, and store their chunks.

    Existing chunks from the same source documents are replaced.
    Returns the number of chunks stored.
    """

    knowledge_path = Path(knowledge_dir)

    files = sorted(knowledge_path.glob("*.md"))

    if not files:
        raise FileNotFoundError(
            f"No Markdown documents found in {knowledge_path}"
        )

    if embedding_service is None:
        embedding_service = EmbeddingService()

    records: list[KnowledgeChunk] = []
    sources = [file_path.name for file_path in files]

    # Prepare all new records before changing the database.
    for file_path in files:
        chunks = chunk_document(
            file_path,
            chunk_size=500,
            chunk_overlap=75,
        )

        if not chunks:
            continue

        vectors = embedding_service.embed_documents(
            [chunk.content for chunk in chunks]
        )

        for chunk, vector in zip(chunks, vectors, strict=True):
            records.append(
                KnowledgeChunk(
                    content=chunk.content,
                    source=chunk.source,
                    chunk_index=chunk.chunk_index,
                    embedding=vector,
                )
            )

    try:
        # Remove previous versions of these source documents.
        db.execute(
            delete(KnowledgeChunk).where(
                KnowledgeChunk.source.in_(sources)
            )
        )

        # Store the newly generated chunks.
        db.add_all(records)

        db.commit()

    except Exception:
        db.rollback()
        raise

    return len(records)
