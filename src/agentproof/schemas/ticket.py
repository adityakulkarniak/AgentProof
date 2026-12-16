
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


# Allowed priority values
TicketPriority = Literal["low", "normal", "high", "urgent"]


class TicketCreate(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    title: str = Field(
        min_length=1,
        max_length=200,
    )

    description: str = Field(
        min_length=1,
    )

    priority: TicketPriority = "normal"


class TicketRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    description: str
    status: str
    priority: TicketPriority
    created_at: datetime
    updated_at: datetime
