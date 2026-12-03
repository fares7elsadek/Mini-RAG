from datetime import UTC, datetime
from typing import Any
import uuid

from pgvector.sqlalchemy import VECTOR
from sqlalchemy import DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column

from .Base import Base


class VectorEmbedding(Base):
    __tablename__ = "vector_embeddings"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
    )

    namespace: Mapped[str] = mapped_column(
        String(128),
        nullable=False,
        index=True,
    )

    chunk_id: Mapped[int | None] = mapped_column(
        ForeignKey("data_chunks.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )

    document_id: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
        index=True,
    )

    text: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    metadata_: Mapped[dict[str, Any]] = mapped_column(
        "metadata",
        JSONB,
        nullable=False,
        default=dict,
    )

    embedding: Mapped[list[float]] = mapped_column(
        VECTOR(),
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        nullable=False,
    )
