from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

from .dtos.RetrievedDocument import RetrievedDocument
from .dtos.VectorRecord import VectorRecord


class VectorDbInterface(ABC):
    """Backend-agnostic, async vector store contract modeled around logical namespaces."""

    @abstractmethod
    async def connect(self) -> None:
        pass

    @abstractmethod
    async def disconnect(self) -> None:
        pass

    @abstractmethod
    async def health_check(self) -> bool:
        pass

    @abstractmethod
    async def ensure_namespace(self, namespace: str, dimension: int) -> None:
        pass

    @abstractmethod
    async def namespace_exists(self, namespace: str) -> bool:
        pass

    @abstractmethod
    async def delete_namespace(self, namespace: str) -> int:
        pass

    @abstractmethod
    async def upsert(
        self,
        namespace: str,
        records: Sequence[VectorRecord],
        batch_size: int = 100,
    ) -> int:
        pass

    @abstractmethod
    async def delete(
        self,
        namespace: str,
        ids: Sequence[str] | None = None,
        metadata_filter: dict[str, Any] | None = None,
    ) -> int:
        pass

    @abstractmethod
    async def search(
        self,
        namespace: str,
        query_vector: list[float],
        top_k: int = 5,
        metadata_filter: dict[str, Any] | None = None,
        score_threshold: float | None = None,
    ) -> list[RetrievedDocument]:
        pass
