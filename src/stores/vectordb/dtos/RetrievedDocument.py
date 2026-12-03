from typing import Any

from pydantic import BaseModel, Field


class RetrievedDocument(BaseModel):
    id: str
    text: str
    score: float
    metadata: dict[str, Any] = Field(default_factory=dict)
    chunk_id: int | None = None
    document_id: int | None = None
