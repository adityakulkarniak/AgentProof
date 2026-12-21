
from dataclasses import dataclass
from pathlib import Path


@dataclass
class DocumentChunk:
    content: str
    source: str
    chunk_index: int


def split_text(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[str]:
    """
    Split text into overlapping chunks.

    chunk_size: maximum approximate characters per chunk.
    chunk_overlap: characters shared between neighboring chunks.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be non-negative and smaller than chunk_size."
        )

    text = text.strip()

    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        # Prefer ending at a word boundary when practical.
        if end < len(text):
            boundary = text.rfind(" ", start + int(chunk_size * 0.6), end)
            if boundary != -1:
                end = boundary

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        # Move forward while retaining some overlapping text.
        start = end - chunk_overlap

    return chunks


def chunk_document(
    file_path: str | Path,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[DocumentChunk]:
    """Read one document and return chunks with source metadata."""

    path = Path(file_path)
    text = path.read_text(encoding="utf-8-sig")

    pieces = split_text(
        text,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    return [
        DocumentChunk(
            content=piece,
            source=path.name,
            chunk_index=index,
        )
        for index, piece in enumerate(pieces)
    ]
