
from typing import Any, TYPE_CHECKING

from sqlalchemy import ForeignKey, Integer, Text, JSON,Index
from sqlalchemy.orm import Mapped, mapped_column, relationship
from pgvector.sqlalchemy import VECTOR
from helper import Settings, get_settings

from .Base import Base

if TYPE_CHECKING:
    from .project import Project
    from .document import Document


settings: Settings = get_settings()

class DataChunk(Base):
    __tablename__ = "data_chunks"


    __table_args__ = (
        Index(
            "ix_data_chunks_embedding",
            "embedding",
            postgresql_using= settings.PGVECTOR_INDEX_TYPE,
            postgresql_ops={
                "embedding": settings.PGVECTOR_DISTANCE_METHOD
            },
            postgresql_with={
                "m": 16,
                "ef_construction": 64
            }
        ),
    )

    id: Mapped[int] = mapped_column(
        primary_key=True,
        index=True
    )

    chunk_txt: Mapped[str] = mapped_column(
        Text,
        nullable=False
    )

    chunk_metadata: Mapped[dict[str, Any]] = mapped_column(
        JSON,
        nullable=False,
        default=dict
    )

    chunk_order: Mapped[int] = mapped_column(
        Integer,
        nullable=False
    )

    chunk_project_id: Mapped[int] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"),
        nullable=False,
        index=True
    )

    chunk_document_id: Mapped[int] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True
    )

    project: Mapped["Project"] = relationship(
        back_populates="chunks"
    )

    document: Mapped["Document"] = relationship(
        back_populates="chunks"
    )

    embedding: Mapped[list[float]] = mapped_column(
        VECTOR(settings.EMBEDDING_MODEL_SIZE)
    )
