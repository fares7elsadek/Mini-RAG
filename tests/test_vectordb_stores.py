from unittest.mock import patch

import pytest
from qdrant_client import QdrantClient, models

from stores.vectordb.dtos.RetrievedDocument import RetrievedDocument
from stores.vectordb.providers.QDrantDb import QDrantDbProvider
from stores.vectordb.VectorDBEnum import DistanceMethodEnums, VectorDbEnums
from stores.vectordb.VectorDbFactory import VectorDbFactory
from tests.conftest import make_test_settings


class TestVectorDbFactory:
    def test_create_qdrant_cosine_and_dot(self, tmp_path, monkeypatch):
        settings_cosine = make_test_settings(VEC_DB_DISTANCE_METHOD="COSINE", VEC_DB_PATH="qdb")
        monkeypatch.setattr("stores.vectordb.VectorDbFactory.get_settings", lambda: settings_cosine)
        monkeypatch.setattr("controllers.BaseController.BaseController.get_database_path", lambda self, n: str(tmp_path))

        factory = VectorDbFactory()
        provider = factory.create(VectorDbEnums.QDRANT.value)
        assert isinstance(provider, QDrantDbProvider)
        assert provider.distance_method == models.Distance.COSINE

        settings_dot = make_test_settings(VEC_DB_DISTANCE_METHOD="DOT", VEC_DB_PATH="qdb")
        monkeypatch.setattr("stores.vectordb.VectorDbFactory.get_settings", lambda: settings_dot)
        dot_provider = VectorDbFactory().create(VectorDbEnums.QDRANT.value)
        assert dot_provider.distance_method == models.Distance.DOT

    @pytest.mark.parametrize("unsupported_provider", ["UNKNOWN_DB", "PINECONE", "", None, "qdrant"])
    def test_create_unsupported_provider_raises_exception(self, unsupported_provider):
        factory = VectorDbFactory()

        with (
            patch("stores.vectordb.VectorDbFactory.QDrantDbProvider") as mock_qdrant_provider,
            patch.object(factory.base_controller, "get_database_path") as mock_get_db_path,
        ):
            with pytest.raises(
                Exception,
                match=f"The app does not support '{unsupported_provider}' provider\\.",
            ):
                factory.create(unsupported_provider)

            mock_get_db_path.assert_not_called()
            mock_qdrant_provider.assert_not_called()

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


class TestQDrantDbProvider:
    @pytest.fixture
    def qdrant_provider(self):
        provider = QDrantDbProvider(
            db_path=":memory:",
            distance_method=DistanceMethodEnums.COSINE,
        )
        # Connect directly to an in-memory Qdrant instance (zero disk I/O, zero external service)
        provider.client = QdrantClient(":memory:")
        yield provider
        provider.disconnect()

    def test_connect_and_disconnect(self):
        provider = QDrantDbProvider(db_path="/fake/path", distance_method=DistanceMethodEnums.DOT)
        assert provider.distance_method == models.Distance.DOT
        with patch("stores.vectordb.providers.QDrantDb.QdrantClient") as mock_cls:
            provider.connect()
            mock_cls.assert_called_once_with(path="/fake/path")
            assert provider.client is not None
        provider.disconnect()
        assert provider.client is None

    def test_collection_lifecycle(self, qdrant_provider):
        col = "test_col"
        assert qdrant_provider.is_collection_existed(col) is False

        assert qdrant_provider.create_collection(col, embedding_size=4) is True
        assert qdrant_provider.is_collection_existed(col) is True

        # Creating again without do_reset returns False
        assert qdrant_provider.create_collection(col, embedding_size=4, do_reset=False) is False

        # Creating with do_reset=True recreates and returns True
        assert qdrant_provider.create_collection(col, embedding_size=4, do_reset=True) is True

        all_cols = qdrant_provider.list_all_collections()
        assert any(c.name == col for c in all_cols.collections)

        info = qdrant_provider.get_collection_info(col)
        assert info is not None

        qdrant_provider.delete_collection(col)
        assert qdrant_provider.is_collection_existed(col) is False

    def test_insert_one_and_search(self, qdrant_provider):
        col = "single_col"
        assert qdrant_provider.insert_one(col, "hello", [1.0, 0.0, 0.0, 0.0]) is False
        assert qdrant_provider.search_by_vector(col, [1.0, 0.0, 0.0, 0.0]) is False

        qdrant_provider.create_collection(col, embedding_size=4)
        assert qdrant_provider.insert_one(
            col,
            text="FastAPI is a Python web framework.",
            vector=[1.0, 0.0, 0.0, 0.0],
            metadata={"source": "doc1.txt"},
        ) is True
        assert qdrant_provider.insert_one(
            col,
            text="Unrelated text.",
            vector=[0.0, 1.0, 0.0, 0.0],
        ) is True

        hits = qdrant_provider.search_by_vector(col, [0.99, 0.01, 0.0, 0.0], limit=2)
        assert len(hits) == 2
        assert all(isinstance(h, RetrievedDocument) for h in hits)
        assert hits[0].text == "FastAPI is a Python web framework."
        assert hits[0].score > hits[1].score

    def test_insert_many_validation_and_batching(self, qdrant_provider):
        col = "batch_col"
        # Missing collection
        assert qdrant_provider.insert_many(col, ["a"], [[1.0, 0.0, 0.0, 0.0]]) is False

        qdrant_provider.create_collection(col, embedding_size=4)

        # Length mismatches and invalid batch size
        assert qdrant_provider.insert_many(col, ["a", "b"], [[1.0, 0.0, 0.0, 0.0]]) is False
        assert qdrant_provider.insert_many(
            col,
            ["a", "b"],
            [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
            metadata=[{"k": 1}],
        ) is False
        assert qdrant_provider.insert_many(
            col,
            ["a", "b"],
            [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
            record_ids=["id1"],
        ) is False
        assert qdrant_provider.insert_many(
            col,
            ["a"],
            [[1.0, 0.0, 0.0, 0.0]],
            batch_size=0,
        ) is False

        # Valid multi-batch insert
        texts = [f"chunk {i}" for i in range(5)]
        vectors = [[float(i == j) for j in range(4)] if i < 4 else [0.5, 0.5, 0.0, 0.0] for i in range(5)]
        metadatas = [{"idx": i} for i in range(5)]
        assert qdrant_provider.insert_many(
            col,
            texts=texts,
            vectors=vectors,
            metadata=metadatas,
            batch_size=2,
        ) is True

        results = qdrant_provider.search_by_vector(col, [1.0, 0.0, 0.0, 0.0], limit=3)
        assert len(results) == 3
        assert results[0].text == "chunk 0"
