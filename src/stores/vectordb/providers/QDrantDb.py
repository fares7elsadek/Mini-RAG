from collections.abc import Sequence
import logging
from typing import Any

from qdrant_client import AsyncQdrantClient, models

from ..dtos.RetrievedDocument import RetrievedDocument
from ..dtos.VectorRecord import VectorRecord
from ..exceptions import VectorStoreError
from ..VectorDBEnum import DistanceMethodEnums
from ..VectorDbInterface import VectorDbInterface


class QDrantDbProvider(VectorDbInterface):
    """Async Qdrant implementation of VectorDbInterface."""

    def __init__(
        self,
        db_path: str | None = None,
        distance_method: DistanceMethodEnums = DistanceMethodEnums.COSINE,
        url: str | None = None,
        api_key: str | None = None,
    ):
        self.client: AsyncQdrantClient | None = None
        self.db_path = db_path
        self.url = url
        self.api_key = api_key
        self.logger = logging.getLogger(__name__)

        match distance_method:
            case DistanceMethodEnums.COSINE:
                self.distance_method = models.Distance.COSINE
            case DistanceMethodEnums.DOT:
                self.distance_method = models.Distance.DOT
            case _:
                raise VectorStoreError(
                    f"Unsupported distance method for Qdrant: '{distance_method}'."
                )

    @staticmethod
    def _collection_name(namespace: str) -> str:
        return f"ns_{namespace}"

    def _require_client(self) -> AsyncQdrantClient:
        if self.client is None:
            raise VectorStoreError("Qdrant client is not connected. Call connect() first.")
        return self.client

    @staticmethod
    def _build_metadata_filter(metadata_filter: dict[str, Any] | None) -> models.Filter | None:
        if not metadata_filter:
            return None
        conditions = [
            models.FieldCondition(
                key=f"metadata.{key}",
                match=models.MatchValue(value=value),
            )
            for key, value in metadata_filter.items()
        ]
        return models.Filter(must=conditions)

    async def connect(self) -> None:
        if self.url:
            self.client = AsyncQdrantClient(url=self.url, api_key=self.api_key)
        elif self.db_path == ":memory:":
            self.client = AsyncQdrantClient(":memory:")
        elif self.db_path:
            self.client = AsyncQdrantClient(path=self.db_path)
        else:
            raise VectorStoreError("QDrantDbProvider requires either 'url' or 'db_path'.")

    async def disconnect(self) -> None:
        if self.client is not None:
            await self.client.close()
            self.client = None

    async def health_check(self) -> bool:
        if self.client is None:
            return False
        try:
            await self.client.get_collections()
            return True
        except Exception:
            self.logger.exception("Qdrant health check failed.")
            return False

    async def ensure_namespace(self, namespace: str, dimension: int) -> None:
        if dimension <= 0:
            raise VectorStoreError("Embedding dimension must be greater than zero.")

        client = self._require_client()
        collection_name = self._collection_name(namespace)

        if not await client.collection_exists(collection_name=collection_name):
            await client.create_collection(
                collection_name=collection_name,
                vectors_config=models.VectorParams(
                    size=dimension,
                    distance=self.distance_method,
                ),
            )
            return

        info = await client.get_collection(collection_name=collection_name)
        vectors_cfg = info.config.params.vectors
        existing_dim = getattr(vectors_cfg, "size", None)
        if existing_dim is not None and existing_dim != dimension:
            raise VectorStoreError(
                f"Dimension mismatch on Qdrant collection '{collection_name}': "
                f"collection has {existing_dim}, but model requires {dimension}."
            )

    async def namespace_exists(self, namespace: str) -> bool:
        client = self._require_client()
        return await client.collection_exists(
            collection_name=self._collection_name(namespace)
        )

    async def delete_namespace(self, namespace: str) -> int:
        client = self._require_client()
        collection_name = self._collection_name(namespace)
        if not await client.collection_exists(collection_name=collection_name):
            return 0

        count_resp = await client.count(collection_name=collection_name, exact=True)
        await client.delete_collection(collection_name=collection_name)
        return int(count_resp.count)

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

        client = self._require_client()
        collection_name = self._collection_name(namespace)
        if not await client.collection_exists(collection_name=collection_name):
            raise VectorStoreError(
                f"Namespace '{namespace}' does not exist. Call ensure_namespace() first."
            )

        for i in range(0, len(records), batch_size):
            batch = records[i : i + batch_size]
            points = [
                models.PointStruct(
                    id=record.id,
                    vector=record.vector,
                    payload={
                        "text": record.text,
                        "metadata": record.metadata or {},
                        "chunk_id": record.chunk_id,
                        "document_id": record.document_id,
                    },
                )
                for record in batch
            ]
            await client.upsert(
                collection_name=collection_name,
                points=points,
            )

        return len(records)

    async def delete(
        self,
        namespace: str,
        ids: Sequence[str] | None = None,
        metadata_filter: dict[str, Any] | None = None,
    ) -> int:
        if not ids and not metadata_filter:
            raise VectorStoreError("Must provide 'ids' or 'metadata_filter' to delete records.")

        client = self._require_client()
        collection_name = self._collection_name(namespace)
        if not await client.collection_exists(collection_name=collection_name):
            return 0

        before = (await client.count(collection_name=collection_name, exact=True)).count

        if ids and metadata_filter:
            meta_filter = self._build_metadata_filter(metadata_filter)
            combined_must = [
                models.HasIdCondition(has_id=list(ids)),
                *(meta_filter.must if meta_filter and meta_filter.must else []),
            ]
            selector = models.FilterSelector(filter=models.Filter(must=combined_must))
        elif ids:
            selector = models.PointIdsList(points=list(ids))
        else:
            selector = models.FilterSelector(
                filter=self._build_metadata_filter(metadata_filter)
            )

        await client.delete(
            collection_name=collection_name,
            points_selector=selector,
        )

        after = (await client.count(collection_name=collection_name, exact=True)).count
        return max(0, int(before) - int(after))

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

        client = self._require_client()
        collection_name = self._collection_name(namespace)
        if not await client.collection_exists(collection_name=collection_name):
            return []

        results = await client.query_points(
            collection_name=collection_name,
            query=query_vector,
            limit=top_k,
            query_filter=self._build_metadata_filter(metadata_filter),
            score_threshold=score_threshold,
            with_payload=True,
            with_vectors=False,
        )

        return [
            RetrievedDocument(
                id=str(point.id),
                text=(point.payload or {}).get("text", ""),
                score=float(point.score),
                metadata=(point.payload or {}).get("metadata") or {},
                chunk_id=(point.payload or {}).get("chunk_id"),
                document_id=(point.payload or {}).get("document_id"),
            )
            for point in results.points
        ]
