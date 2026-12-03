from typing import Any
from uuid import NAMESPACE_URL, uuid5

from pydantic import BaseModel, Field


def make_record_id(namespace: str, chunk_id: int | str) -> str:
    """Generate a deterministic UUID string for idempotent vector upserts."""
    return str(uuid5(NAMESPACE_URL, f"{namespace}:{chunk_id}"))


class VectorRecord(BaseModel):
    id: str
    vector: list[float]
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    chunk_id: int | None = None
    document_id: int | None = None
