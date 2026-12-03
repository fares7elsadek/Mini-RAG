from collections.abc import Sequence
from datetime import UTC, datetime
import json
import logging
import re
from typing import Any
import uuid

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from ..dtos.RetrievedDocument import RetrievedDocument
from ..dtos.VectorRecord import VectorRecord
from ..exceptions import VectorStoreError
from ..VectorDBEnum import DistanceMethodEnums, PgVectorIndexType
from ..VectorDbInterface import VectorDbInterface


_VALID_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_VECTOR_DIM_RE = re.compile(r"^vector\((\d+)\)$")


class PGVectorDbProvider(VectorDbInterface):
    """PostgreSQL + pgvector implementation of VectorDbInterface."""

    def __init__(
        self,
        engine: AsyncEngine,
        distance_method: DistanceMethodEnums = DistanceMethodEnums.COSINE,
        index_type: PgVectorIndexType = PgVectorIndexType.HNSW,
        table_name: str = "vector_embeddings",
    ):
        if engine is None:
            raise VectorStoreError("PGVectorDbProvider requires an AsyncEngine instance.")
        if not _VALID_IDENT.match(table_name):
            raise VectorStoreError(f"Invalid table name: '{table_name}'.")

        self.engine = engine
        self.index_type = index_type
        self.table_name = table_name
        self.logger = logging.getLogger(__name__)

        match distance_method:
            case DistanceMethodEnums.COSINE:
                self.distance_method = distance_method
                self._distance_op = "<=>"
            case DistanceMethodEnums.DOT:
                self.distance_method = distance_method
                self._distance_op = "<#>"
            case _:
                raise VectorStoreError(
                    f"Unsupported distance method for PGVector: '{distance_method}'."
                )

    def _normalize_score(self, distance: float) -> float:
        """Convert pgvector distance to a higher-is-better similarity score."""
        if self.distance_method == DistanceMethodEnums.COSINE:
            return 1.0 - float(distance)
        # DOT uses <#> (negative inner product)
        return -float(distance)

    @staticmethod
    def _format_vector(vector: list[float]) -> str:
        return "[" + ",".join(str(float(x)) for x in vector) + "]"

    @staticmethod
    def _parse_uuid(value: str) -> uuid.UUID:
        try:
            return uuid.UUID(str(value))
        except (ValueError, AttributeError) as exc:
            raise VectorStoreError(f"Invalid UUID record id: '{value}'.") from exc

    async def connect(self) -> None:
        try:
            async with self.engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
        except Exception as exc:
            raise VectorStoreError(f"Failed to connect to PostgreSQL: {exc}") from exc

    async def disconnect(self) -> None:
        # Engine lifecycle is owned by the application lifespan.
        return None

    async def health_check(self) -> bool:
        try:
            async with self.engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
            return True
        except Exception:
            self.logger.exception("PGVector health check failed.")
            return False

    async def ensure_namespace(self, namespace: str, dimension: int) -> None:
        if dimension <= 0:
            raise VectorStoreError("Embedding dimension must be greater than zero.")

        async with self.engine.connect() as conn:
            ext_result = await conn.execute(
                text("SELECT extname FROM pg_extension WHERE extname = 'vector'")
            )
            if ext_result.scalar_one_or_none() is None:
                raise VectorStoreError(
                    "The 'vector' PostgreSQL extension is not installed. "
                    "Run 'alembic upgrade head' to initialize pgvector."
                )

            col_result = await conn.execute(
                text(
                    "SELECT format_type(a.atttypid, a.atttypmod) "
                    "FROM pg_attribute a "
                    "JOIN pg_class c ON a.attrelid = c.oid "
                    "JOIN pg_namespace n ON c.relnamespace = n.oid "
                    "WHERE c.relname = :table_name "
                    "AND a.attname = 'embedding' "
                    "AND a.attnum > 0 "
                    "AND NOT a.attisdropped "
                    "AND n.nspname = current_schema()"
                ),
                {"table_name": self.table_name},
            )
            col_type = col_result.scalar_one_or_none()
            if col_type is None:
                raise VectorStoreError(
                    f"Table '{self.table_name}' or its 'embedding' column does not exist. "
                    "Run 'alembic upgrade head' first."
                )

            match = _VECTOR_DIM_RE.match(col_type)
            if match:
                schema_dim = int(match.group(1))
                if schema_dim != dimension:
                    raise VectorStoreError(
                        f"Dimension mismatch on '{self.table_name}.embedding': "
                        f"schema has {schema_dim}, but model requires {dimension}. "
                        "Create a migration and re-index your documents."
                    )

    async def namespace_exists(self, namespace: str) -> bool:
        async with self.engine.connect() as conn:
            result = await conn.execute(
                text(
                    f"SELECT EXISTS (SELECT 1 FROM {self.table_name} WHERE namespace = :namespace)"
                ),
                {"namespace": namespace},
            )
            return bool(result.scalar())

    async def delete_namespace(self, namespace: str) -> int:
        async with self.engine.begin() as conn:
            result = await conn.execute(
                text(f"DELETE FROM {self.table_name} WHERE namespace = :namespace"),
                {"namespace": namespace},
            )
            return result.rowcount or 0

    async def upsert(
        self,
        namespace: str,
        records: Sequence[VectorRecord],
        batch_size: int = 100,
    ) -> int:
        if batch_size <= 0:
            raise VectorStoreError("batch_size must be greater than zero.")
        if not records:
            return 0

        now = datetime.now(UTC)
        rows = [
            {
                "id": str(self._parse_uuid(record.id)),
                "namespace": namespace,
                "chunk_id": record.chunk_id,
                "document_id": record.document_id,
                "text": record.text,
                "metadata": json.dumps(record.metadata or {}),
                "embedding": self._format_vector(record.vector),
                "created_at": now,
            }
            for record in records
        ]

        upsert_sql = text(
            f"INSERT INTO {self.table_name} "
            "(id, namespace, chunk_id, document_id, text, metadata, embedding, created_at) "
            "VALUES ("
            "CAST(:id AS uuid), :namespace, :chunk_id, :document_id, :text, "
            "CAST(:metadata AS jsonb), CAST(:embedding AS vector), :created_at"
            ") "
            "ON CONFLICT (id) DO UPDATE SET "
            "namespace = EXCLUDED.namespace, "
            "chunk_id = EXCLUDED.chunk_id, "
            "document_id = EXCLUDED.document_id, "
            "text = EXCLUDED.text, "
            "metadata = EXCLUDED.metadata, "
            "embedding = EXCLUDED.embedding, "
            "created_at = EXCLUDED.created_at"
        )

        async with self.engine.begin() as conn:
            for i in range(0, len(rows), batch_size):
                batch = rows[i : i + batch_size]
                await conn.execute(upsert_sql, batch)

        return len(rows)

    async def delete(
        self,
        namespace: str,
        ids: Sequence[str] | None = None,
        metadata_filter: dict[str, Any] | None = None,
    ) -> int:
        if not ids and not metadata_filter:
            raise VectorStoreError("Must provide 'ids' or 'metadata_filter' to delete records.")

        where_clauses = ["namespace = :namespace"]
        params: dict[str, Any] = {"namespace": namespace}

        if ids:
            parsed_ids = [str(self._parse_uuid(i)) for i in ids]
            placeholders = []
            for idx, uid in enumerate(parsed_ids):
                key = f"id_{idx}"
                placeholders.append(f"CAST(:{key} AS uuid)")
                params[key] = uid
            where_clauses.append(f"id IN ({', '.join(placeholders)})")

        if metadata_filter:
            where_clauses.append("metadata @> CAST(:metadata_filter AS jsonb)")
            params["metadata_filter"] = json.dumps(metadata_filter)

        stmt = text(f"DELETE FROM {self.table_name} WHERE {' AND '.join(where_clauses)}")
        async with self.engine.begin() as conn:
            result = await conn.execute(stmt, params)
            return result.rowcount or 0

    async def search(
        self,
        namespace: str,
        query_vector: list[float],
        top_k: int = 5,
        metadata_filter: dict[str, Any] | None = None,
        score_threshold: float | None = None,
    ) -> list[RetrievedDocument]:
        if top_k <= 0:
            raise VectorStoreError("top_k must be greater than zero.")
        if not query_vector:
            raise VectorStoreError("query_vector must not be empty.")

        where_clauses = ["namespace = :namespace"]
        params: dict[str, Any] = {
            "namespace": namespace,
            "query_vector": self._format_vector(query_vector),
            "top_k": top_k,
        }

        if metadata_filter:
            where_clauses.append("metadata @> CAST(:metadata_filter AS jsonb)")
            params["metadata_filter"] = json.dumps(metadata_filter)

        where_sql = " AND ".join(where_clauses)
        op = self._distance_op

        query = text(
            f"SELECT id, text, metadata, chunk_id, document_id, "
            f"(embedding {op} CAST(:query_vector AS vector)) AS distance "
            f"FROM {self.table_name} "
            f"WHERE {where_sql} "
            f"ORDER BY embedding {op} CAST(:query_vector AS vector) "
            f"LIMIT :top_k"
        )

        async with self.engine.begin() as conn:
            if metadata_filter and self.index_type == PgVectorIndexType.HNSW:
                try:
                    async with conn.begin_nested():
                        await conn.execute(text("SET LOCAL hnsw.iterative_scan = relaxed_order"))
                except Exception:
                    self.logger.debug("hnsw.iterative_scan not supported by current pgvector version.")

            result = await conn.execute(query, params)
            rows = result.mappings().all()

        documents: list[RetrievedDocument] = []
        for row in rows:
            score = self._normalize_score(row["distance"])
            if score_threshold is not None and score < score_threshold:
                continue
            documents.append(
                RetrievedDocument(
                    id=str(row["id"]),
                    text=row["text"],
                    score=score,
                    metadata=row["metadata"] or {},
                    chunk_id=row["chunk_id"],
                    document_id=row["document_id"],
                )
            )
        return documents
