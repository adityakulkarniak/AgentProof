
"""add knowledge chunks with vector embeddings

Revision ID: 822be13f1dd0
Revises: 6d07f937fa03
Create Date: 2026-12-21

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from pgvector.sqlalchemy import Vector


# revision identifiers, used by Alembic.
revision: str = "822be13f1dd0"
down_revision: Union[str, Sequence[str], None] = "6d07f937fa03"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Create the knowledge chunks table."""

    op.create_table(
        "knowledge_chunks",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("source", sa.String(length=255), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("embedding", Vector(768), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "source",
            "chunk_index",
            name="uq_knowledge_chunks_source_index",
        ),
    )


def downgrade() -> None:
    """Remove the knowledge chunks table."""

    op.drop_table("knowledge_chunks")
