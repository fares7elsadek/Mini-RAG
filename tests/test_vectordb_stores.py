from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch
import uuid

import pytest
from qdrant_client import models

from stores.vectordb.dtos.RetrievedDocument import RetrievedDocument
from stores.vectordb.dtos.VectorRecord import VectorRecord, make_record_id
from stores.vectordb.exceptions import VectorStoreError
from stores.vectordb.providers.PGVectorDb import PGVectorDbProvider
from stores.vectordb.providers.QDrantDb import QDrantDbProvider
from stores.vectordb.VectorDBEnum import DistanceMethodEnums, PgVectorIndexType, VectorDbEnums
from stores.vectordb.VectorDbFactory import VectorDbFactory
from tests.conftest import make_test_settings


def _make_mock_engine(execute_side_effect=None, execute_return_value=None):
    """Build a mock AsyncEngine with async connect() and begin() context managers."""
    mock_conn = AsyncMock()
    if execute_side_effect is not None:
        mock_conn.execute.side_effect = execute_side_effect
    elif execute_return_value is not None:
        mock_conn.execute.return_value = execute_return_value

    @asynccontextmanager
    async def fake_nested():
        yield mock_conn

    mock_conn.begin_nested = fake_nested

    @asynccontextmanager
    async def fake_ctx():
        yield mock_conn

    engine = MagicMock()
    engine.connect = fake_ctx
    engine.begin = fake_ctx
    return engine, mock_conn


class TestVectorDbFactory:
    def test_create_qdrant_cosine_dot_and_url(self, tmp_path, monkeypatch):
        settings_cosine = make_test_settings(VEC_DB_DISTANCE_METHOD="COSINE", VEC_DB_PATH="qdb")
        monkeypatch.setattr("stores.vectordb.VectorDbFactory.get_settings", lambda: settings_cosine)
        monkeypatch.setattr(
            "controllers.BaseController.BaseController.get_database_path",
            lambda self, n: str(tmp_path),
        )

        factory = VectorDbFactory()
        provider = factory.create(VectorDbEnums.QDRANT.value)
        assert isinstance(provider, QDrantDbProvider)
        assert provider.distance_method == models.Distance.COSINE
        assert provider.db_path == str(tmp_path)

        settings_dot_url = make_test_settings(
            VEC_DB_DISTANCE_METHOD="DOT",
            VEC_DB_URL="http://qdrant:6333",
            VEC_DB_API_KEY="secret",
        )
        monkeypatch.setattr("stores.vectordb.VectorDbFactory.get_settings", lambda: settings_dot_url)
        dot_provider = VectorDbFactory().create(VectorDbEnums.QDRANT.value)
        assert isinstance(dot_provider, QDrantDbProvider)
        assert dot_provider.distance_method == models.Distance.DOT
        assert dot_provider.url == "http://qdrant:6333"
        assert dot_provider.api_key == "secret"
        assert dot_provider.db_path is None

    def test_create_pgvector_with_and_without_engine(self, monkeypatch):
        settings = make_test_settings(
            VEC_DB_BACKEND="PGVECTOR",
            VEC_DB_DISTANCE_METHOD="COSINE",
            PGVECTOR_INDEX_TYPE="ivfflat",
        )
        monkeypatch.setattr("stores.vectordb.VectorDbFactory.get_settings", lambda: settings)

        factory = VectorDbFactory()
        with pytest.raises(VectorStoreError, match="AsyncEngine"):
            factory.create(VectorDbEnums.PGVECTOR.value)

        mock_engine = MagicMock()
        provider = factory.create(VectorDbEnums.PGVECTOR.value, engine=mock_engine)
        assert isinstance(provider, PGVectorDbProvider)
        assert provider.engine is mock_engine
        assert provider.distance_method == DistanceMethodEnums.COSINE
        assert provider.index_type == PgVectorIndexType.IVFFLAT

    def test_create_pgvector_invalid_index_type_raises(self, monkeypatch):
        settings = make_test_settings(
            VEC_DB_BACKEND="PGVECTOR",
            PGVECTOR_INDEX_TYPE="btree",
        )
        monkeypatch.setattr("stores.vectordb.VectorDbFactory.get_settings", lambda: settings)

        factory = VectorDbFactory()
        with pytest.raises(VectorStoreError, match="pgvector index type"):
            factory.create(VectorDbEnums.PGVECTOR.value, engine=MagicMock())

    @pytest.mark.parametrize("unsupported_provider", ["UNKNOWN_DB", "PINECONE", "", None, "qdrant"])
    def test_create_unsupported_provider_raises_exception(self, unsupported_provider):
        factory = VectorDbFactory()

        with (
            patch("stores.vectordb.VectorDbFactory.QDrantDbProvider") as mock_qdrant_provider,
            patch("stores.vectordb.VectorDbFactory.PGVectorDbProvider") as mock_pg_provider,
            patch.object(factory.base_controller, "get_database_path") as mock_get_db_path,
        ):
            with pytest.raises(
                Exception,
                match=f"The app does not support '{unsupported_provider}' provider\\.",
            ):
                factory.create(unsupported_provider)

            mock_get_db_path.assert_not_called()
            mock_qdrant_provider.assert_not_called()
            mock_pg_provider.assert_not_called()

    @pytest.mark.parametrize("unsupported_distance", ["EUCLIDEAN", "", "cosine"])
    def test_init_unsupported_distance_method_raises_exception(self, monkeypatch, unsupported_distance):
        settings_invalid = make_test_settings(VEC_DB_DISTANCE_METHOD=unsupported_distance)
        monkeypatch.setattr("stores.vectordb.VectorDbFactory.get_settings", lambda: settings_invalid)

        with patch("stores.vectordb.VectorDbFactory.BaseController") as mock_base_controller:
            with pytest.raises(
                Exception,
                match=f"The app does not support '{unsupported_distance}' distance method\\.",
            ):
                VectorDbFactory()

            mock_base_controller.assert_not_called()


class TestQDrantDbProviderUnit:
    @pytest.mark.anyio
    async def test_connect_modes_and_disconnect(self):
        # Local path
        provider = QDrantDbProvider(db_path="/fake/path", distance_method=DistanceMethodEnums.DOT)
        assert provider.distance_method == models.Distance.DOT
        with patch("stores.vectordb.providers.QDrantDb.AsyncQdrantClient") as mock_cls:
            mock_client = AsyncMock()
            mock_cls.return_value = mock_client
            await provider.connect()
            mock_cls.assert_called_once_with(path="/fake/path")
            assert await provider.health_check() is True
            await provider.disconnect()
            mock_client.close.assert_awaited_once()
            assert provider.client is None
            assert await provider.health_check() is False

        # Remote URL
        remote = QDrantDbProvider(url="http://qdrant:6333", api_key="k")
        with patch("stores.vectordb.providers.QDrantDb.AsyncQdrantClient") as mock_cls:
            mock_cls.return_value = AsyncMock()
            await remote.connect()
            mock_cls.assert_called_once_with(url="http://qdrant:6333", api_key="k")

        # Missing both path and url
        broken = QDrantDbProvider()
        with pytest.raises(VectorStoreError, match="url.*db_path"):
            await broken.connect()

    @pytest.mark.anyio
    async def test_dimension_mismatch_raises(self):
        provider = QDrantDbProvider(db_path=":memory:", distance_method=DistanceMethodEnums.COSINE)
        await provider.connect()
        try:
            await provider.ensure_namespace("proj_dim", dimension=4)
            with pytest.raises(VectorStoreError, match="Dimension mismatch"):
                await provider.ensure_namespace("proj_dim", dimension=8)
        finally:
            await provider.disconnect()


class TestPGVectorDbProviderUnit:
    def test_score_normalization_cosine_and_dot(self):
        engine, _ = _make_mock_engine()
        pg_cos = PGVectorDbProvider(engine=engine, distance_method=DistanceMethodEnums.COSINE)
        assert pg_cos._normalize_score(0.0) == pytest.approx(1.0)
        assert pg_cos._normalize_score(0.25) == pytest.approx(0.75)

        pg_dot = PGVectorDbProvider(engine=engine, distance_method=DistanceMethodEnums.DOT)
        assert pg_dot._normalize_score(-0.9) == pytest.approx(0.9)
        assert pg_dot._normalize_score(0.2) == pytest.approx(-0.2)

    def test_invalid_table_name_and_missing_engine_raise(self):
        with pytest.raises(VectorStoreError, match="AsyncEngine"):
            PGVectorDbProvider(engine=None)

        engine, _ = _make_mock_engine()
        with pytest.raises(VectorStoreError, match="Invalid table name"):
            PGVectorDbProvider(engine=engine, table_name="bad; DROP TABLE users")

    @pytest.mark.anyio
    async def test_connect_disconnect_and_health_check(self):
        engine, mock_conn = _make_mock_engine()
        provider = PGVectorDbProvider(engine=engine)
        await provider.connect()
        assert await provider.health_check() is True
        await provider.disconnect()
        assert mock_conn.execute.await_count == 2

        failing_engine, _ = _make_mock_engine(execute_side_effect=RuntimeError("db down"))
        failing_provider = PGVectorDbProvider(engine=failing_engine)
        with pytest.raises(VectorStoreError, match="Failed to connect"):
            await failing_provider.connect()
        assert await failing_provider.health_check() is False

    @pytest.mark.anyio
    async def test_ensure_namespace_validation_branches(self):
        # Missing vector extension
        res_none = MagicMock()
        res_none.scalar_one_or_none.return_value = None
        engine, _ = _make_mock_engine(execute_return_value=res_none)
        provider = PGVectorDbProvider(engine=engine)
        with pytest.raises(VectorStoreError, match="extension is not installed"):
            await provider.ensure_namespace("project_1", dimension=4)

        # Extension exists, table missing
        res_ext = MagicMock()
        res_ext.scalar_one_or_none.return_value = "vector"
        engine, _ = _make_mock_engine(execute_side_effect=[res_ext, res_none])
        provider = PGVectorDbProvider(engine=engine)
        with pytest.raises(VectorStoreError, match="does not exist"):
            await provider.ensure_namespace("project_1", dimension=4)

        # Dimension mismatch
        res_dim8 = MagicMock()
        res_dim8.scalar_one_or_none.return_value = "vector(8)"
        engine, _ = _make_mock_engine(execute_side_effect=[res_ext, res_dim8])
        provider = PGVectorDbProvider(engine=engine)
        with pytest.raises(VectorStoreError, match="Dimension mismatch"):
            await provider.ensure_namespace("project_1", dimension=4)

        # Matching dimension succeeds
        res_dim4 = MagicMock()
        res_dim4.scalar_one_or_none.return_value = "vector(4)"
        engine, _ = _make_mock_engine(execute_side_effect=[res_ext, res_dim4])
        provider = PGVectorDbProvider(engine=engine)
        await provider.ensure_namespace("project_1", dimension=4)

    @pytest.mark.anyio
    async def test_upsert_delete_and_search_sql(self):
        rid = make_record_id("project_1", 10)
        rec = VectorRecord(
            id=rid,
            vector=[1.0, 0.0, 0.0, 0.0],
            text="FastAPI",
            metadata={"source": "doc.txt"},
            chunk_id=10,
            document_id=1,
        )

        # Upsert executes batched ON CONFLICT statement
        engine, mock_conn = _make_mock_engine()
        provider = PGVectorDbProvider(engine=engine, distance_method=DistanceMethodEnums.COSINE)
        assert await provider.upsert("project_1", [rec], batch_size=1) == 1
        assert mock_conn.execute.await_count == 1
        assert await provider.upsert("project_1", []) == 0

        with pytest.raises(VectorStoreError, match="batch_size"):
            await provider.upsert("project_1", [rec], batch_size=0)

        # Delete requires ids or metadata_filter
        with pytest.raises(VectorStoreError, match="ids.*metadata_filter"):
            await provider.delete("project_1")

        res_del = MagicMock(rowcount=2)
        engine, mock_conn = _make_mock_engine(execute_return_value=res_del)
        provider = PGVectorDbProvider(engine=engine)
        assert await provider.delete("project_1", ids=[rid], metadata_filter={"source": "doc.txt"}) == 2

        # Search builds SQL with iterative_scan, normalizes score, applies threshold
        row_high = {
            "id": uuid.UUID(rid),
            "text": "FastAPI",
            "metadata": {"source": "doc.txt"},
            "chunk_id": 10,
            "document_id": 1,
            "distance": 0.1,  # cosine score = 0.9
        }
        row_low = {
            "id": uuid.uuid4(),
            "text": "Unrelated",
            "metadata": {"source": "doc.txt"},
            "chunk_id": 11,
            "document_id": 1,
            "distance": 0.8,  # cosine score = 0.2
        }
        res_search = MagicMock()
        res_search.mappings.return_value.all.return_value = [row_high, row_low]

        engine, mock_conn = _make_mock_engine(execute_side_effect=[MagicMock(), res_search])
        provider = PGVectorDbProvider(engine=engine, distance_method=DistanceMethodEnums.COSINE)
        hits = await provider.search(
            namespace="project_1",
            query_vector=[1.0, 0.0, 0.0, 0.0],
            top_k=5,
            metadata_filter={"source": "doc.txt"},
            score_threshold=0.5,
        )
        assert len(hits) == 1
        assert isinstance(hits[0], RetrievedDocument)
        assert hits[0].id == rid
        assert hits[0].score == pytest.approx(0.9)
        assert hits[0].chunk_id == 10
        assert hits[0].document_id == 1
        # Verify iterative_scan was set before the SELECT
        first_sql = str(mock_conn.execute.await_args_list[0].args[0])
        second_sql = str(mock_conn.execute.await_args_list[1].args[0])
        assert "hnsw.iterative_scan" in first_sql
        assert "<=>" in second_sql
        assert "metadata @>" in second_sql
