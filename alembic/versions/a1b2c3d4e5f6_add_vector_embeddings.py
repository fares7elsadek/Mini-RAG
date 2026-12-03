"""add vector_embeddings table

Revision ID: a1b2c3d4e5f6
Revises: 392a2d25bb79
Create Date: 2026-12-03 17:15:00.000000

"""
from typing import Sequence, Union

from alembic import op
from pgvector.sqlalchemy import VECTOR
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from src.helper.config import get_settings


# revision identifiers, used by Alembic.
revision: str = "a1b2c3d4e5f6"
down_revision: Union[str, Sequence[str], None] = "392a2d25bb79"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


_DISTANCE_OPS = {
    "COSINE": "vector_cosine_ops",
    "DOT": "vector_ip_ops",
}


def upgrade() -> None:
    """Create pgvector extension and dedicated vector_embeddings table."""
    settings = get_settings()
    embedding_size = settings.EMBEDDING_MODEL_SIZE
    if not embedding_size or embedding_size <= 0:
        raise ValueError("EMBEDDING_MODEL_SIZE must be a positive integer to run migration.")

    distance_key = settings.VEC_DB_DISTANCE_METHOD.upper()
    if distance_key not in _DISTANCE_OPS:
        raise ValueError(
            f"Unsupported VEC_DB_DISTANCE_METHOD '{settings.VEC_DB_DISTANCE_METHOD}'. "
            f"Expected one of {list(_DISTANCE_OPS.keys())}."
        )
    ops_class = _DISTANCE_OPS[distance_key]

    index_type = settings.PGVECTOR_INDEX_TYPE.lower()
    if index_type not in ("hnsw", "ivfflat"):
        raise ValueError(
            f"Unsupported PGVECTOR_INDEX_TYPE '{settings.PGVECTOR_INDEX_TYPE}'. "
            "Expected 'hnsw' or 'ivfflat'."
        )

    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "vector_embeddings",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("namespace", sa.String(length=128), nullable=False),
        sa.Column("chunk_id", sa.Integer(), nullable=True),
        sa.Column("document_id", sa.Integer(), nullable=True),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("metadata", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("embedding", VECTOR(embedding_size), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["chunk_id"], ["data_chunks.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )

    op.create_index("ix_vector_embeddings_namespace", "vector_embeddings", ["namespace"])
    op.create_index("ix_vector_embeddings_chunk_id", "vector_embeddings", ["chunk_id"])
    op.create_index("ix_vector_embeddings_document_id", "vector_embeddings", ["document_id"])
    op.create_index(
        "ix_vector_embeddings_metadata_gin",
        "vector_embeddings",
        ["metadata"],
        postgresql_using="gin",
    )

    index_with = {"m": 16, "ef_construction": 64} if index_type == "hnsw" else {"lists": 100}
    op.create_index(
        "ix_vector_embeddings_embedding",
        "vector_embeddings",
        ["embedding"],
        postgresql_using=index_type,
        postgresql_ops={"embedding": ops_class},
        postgresql_with=index_with,
    )


def downgrade() -> None:
    """Drop vector_embeddings table and indexes."""
    op.drop_index("ix_vector_embeddings_embedding", table_name="vector_embeddings")
    op.drop_index("ix_vector_embeddings_metadata_gin", table_name="vector_embeddings")
    op.drop_index("ix_vector_embeddings_document_id", table_name="vector_embeddings")
    op.drop_index("ix_vector_embeddings_chunk_id", table_name="vector_embeddings")
    op.drop_index("ix_vector_embeddings_namespace", table_name="vector_embeddings")
    op.drop_table("vector_embeddings")
