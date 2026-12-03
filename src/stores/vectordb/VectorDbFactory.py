from sqlalchemy.ext.asyncio import AsyncEngine

from controllers.BaseController import BaseController
from helper.config import Settings, get_settings

from .exceptions import VectorStoreError
from .providers import PGVectorDbProvider, QDrantDbProvider
from .VectorDBEnum import DistanceMethodEnums, PgVectorIndexType, VectorDbEnums
from .VectorDbInterface import VectorDbInterface


class VectorDbFactory:

    def __init__(self):
        self.config: Settings = get_settings()

        self.distance_method: DistanceMethodEnums | None = None

        match self.config.VEC_DB_DISTANCE_METHOD:
            case "COSINE":
                self.distance_method = DistanceMethodEnums.COSINE
            case "DOT":
                self.distance_method = DistanceMethodEnums.DOT
            case _:
                raise Exception(
                    f"The app does not support '{self.config.VEC_DB_DISTANCE_METHOD}' distance method."
                )

        self.base_controller = BaseController()

    def _resolve_pgvector_index_type(self) -> PgVectorIndexType:
        index_raw = (self.config.PGVECTOR_INDEX_TYPE or "hnsw").lower()
        match index_raw:
            case PgVectorIndexType.HNSW.value:
                return PgVectorIndexType.HNSW
            case PgVectorIndexType.IVFFLAT.value:
                return PgVectorIndexType.IVFFLAT
            case _:
                raise VectorStoreError(
                    f"The app does not support '{self.config.PGVECTOR_INDEX_TYPE}' pgvector index type."
                )

    def create(
        self,
        provider: str,
        *,
        engine: AsyncEngine | None = None,
    ) -> VectorDbInterface:
        match provider:
            case VectorDbEnums.QDRANT.value:
                db_path = (
                    self.base_controller.get_database_path(self.config.VEC_DB_PATH)
                    if not self.config.VEC_DB_URL and self.config.VEC_DB_PATH
                    else None
                )
                return QDrantDbProvider(
                    db_path=db_path,
                    distance_method=self.distance_method,
                    url=self.config.VEC_DB_URL or None,
                    api_key=self.config.VEC_DB_API_KEY or None,
                )
            case VectorDbEnums.PGVECTOR.value:
                if engine is None:
                    raise VectorStoreError("PGVECTOR requires the SQLAlchemy AsyncEngine.")
                return PGVectorDbProvider(
                    engine=engine,
                    distance_method=self.distance_method,
                    index_type=self._resolve_pgvector_index_type(),
                )
            case _:
                raise Exception(f"The app does not support '{provider}' provider.")
