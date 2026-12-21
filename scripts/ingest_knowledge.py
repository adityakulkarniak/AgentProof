
from pathlib import Path

from agentproof.db.database import SessionLocal
from agentproof.ingestion.service import ingest_knowledge_base


PROJECT_ROOT = Path(__file__).resolve().parents[1]
KNOWLEDGE_DIR = PROJECT_ROOT / "data" / "knowledge_base"


def main() -> None:
    print("Starting AgentProof knowledge ingestion...")

    with SessionLocal() as db:
        total_chunks = ingest_knowledge_base(
            db=db,
            knowledge_dir=KNOWLEDGE_DIR,
        )

    print("\nKnowledge ingestion completed successfully.")
    print(f"Knowledge directory: {KNOWLEDGE_DIR}")
    print(f"Chunks stored: {total_chunks}")


if __name__ == "__main__":
    main()
