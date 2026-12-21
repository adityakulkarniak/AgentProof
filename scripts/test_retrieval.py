
from agentproof.db.database import SessionLocal
from agentproof.retrieval.service import retrieve_chunks


QUESTIONS = [
    "How long does a password reset link remain valid?",
    "What is the refund processing time?",
    "When should a customer support issue be escalated?",
]


def main() -> None:
    with SessionLocal() as db:
        for question in QUESTIONS:
            print("\n" + "=" * 75)
            print(f"QUESTION: {question}")
            print("=" * 75)

            results = retrieve_chunks(
                db=db,
                question=question,
                top_k=3,
            )

            for rank, chunk in enumerate(results, start=1):
                print(f"\nRank: {rank}")
                print(f"Source: {chunk.source}")
                print(f"Chunk index: {chunk.chunk_index}")
                print(f"Cosine distance: {chunk.distance:.4f}")
                print(f"Similarity: {chunk.similarity:.4f}")
                print(f"Content:\n{chunk.content[:400]}")


if __name__ == "__main__":
    main()
