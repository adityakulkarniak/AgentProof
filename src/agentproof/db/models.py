
from datetime import datetime

from sqlalchemy import DateTime, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from agentproof.db.base import Base


class Ticket(Base):
    __tablename__ = "tickets"

    # Unique identifier for each ticket
    id: Mapped[int] = mapped_column(primary_key=True)

    # Short title of the support ticket
    title: Mapped[str] = mapped_column(
        String(200),
        nullable=False,
    )

    # Detailed description of the customer's problem
    description: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    # Current ticket status
    status: Mapped[str] = mapped_column(
        String(30),
        default="open",
        nullable=False,
    )
    priority: Mapped[str] = mapped_column(
    String(20),
    default="normal",
    server_default="normal",
    nullable=False,
    )

    # Time when the ticket is created
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    # Time when the ticket is last updated
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )
