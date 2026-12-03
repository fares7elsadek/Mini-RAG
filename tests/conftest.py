from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from httpx import ASGITransport
from sqlalchemy.ext.asyncio import AsyncSession

from app import app
from helper.config import Settings, get_settings
from models.enums.DataBaseEnum import DocumentTypeEnum
from models.schemas.schemas import (
    DataChunkResponse,
    DocumentResponse,
    ProjectResponse,
)
from stores.llm.LLMInterface import LLMInterface
from stores.vectordb.VectorDbInterface import VectorDbInterface


@pytest.fixture
def anyio_backend():
    return "asyncio"


def make_test_settings(**overrides) -> Settings:
    """Create a deterministic Settings instance independent of any .env file."""
    defaults = {
        "APP_NAME": "MINI-RAG-TEST",
        "APP_VERSION": "1.0.0-test",
        "FILE_ALLOWED_TYPES": ["text/plain", "application/pdf"],
        "FILE_MAX_SIZE_IN_MB": 5,
        "FILE_ALLOWED_EXTENSIONS": ["txt", "pdf"],
        "FILE_DEFAULT_CHUNK_SIZE": 1024,
        "MONGODB_CONNECTION_STRING": "mongodb://localhost:27017",
        "MONGODB_DATABASE_NAME": "test_minirag",
        "GENERATION_BACKEND_LITERAL": ["OPENAI", "GEMINI"],
        "GENERATION_BACKEND": "OPENAI",
        "EMBEDDING_BACKEND_LITERAL": ["OPENAI", "GEMINI"],
        "EMBEDDING_BACKEND": "OPENAI",
        "OPENAI_KEY": "test-openai-key",
        "OPENAI_URL": "https://api.openai.com/v1",
        "GENERATION_MODEL_ID": "gpt-4o-mini",
        "EMBEDDING_MODEL_ID": "text-embedding-3-small",
        "EMBEDDING_MODEL_SIZE": 4,
        "INPUT_DEFAULT_MAX_TOKENS": 1000,
        "GENERATE_DEFAULT_MAX_TOKENS": 500,
        "GENERATE_DEFAULT_TEMPERATURE": 0.1,
        "VEC_DB_PATH": "vectordb_test",
        "VEC_DB_URL": None,
        "VEC_DB_API_KEY": None,
        "VEC_DB_DISTANCE_METHOD_LITERAL": ["COSINE", "DOT"],
        "VEC_DB_DISTANCE_METHOD": "COSINE",
        "VEC_DB_BACKEND_LITERAL": ["PGVECTOR", "QDRANT"],
        "VEC_DB_BACKEND": "QDRANT",
        "PGVECTOR_INDEX_TYPE_LITERAL": ["hnsw", "ivfflat"],
        "PGVECTOR_INDEX_TYPE": "hnsw",
        "GEMINI_API_KEY": "test-gemini-key",
        "SQLALCHEMY_DATABASE_CONNECTION": "postgresql+asyncpg://user:pass@localhost:5432/testdb",
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


@pytest.fixture
def test_settings() -> Settings:
    return make_test_settings()


@pytest.fixture(autouse=True)
def patch_get_settings(monkeypatch, test_settings):
    """Ensure get_settings() returns deterministic test settings across modules."""
    get_settings.cache_clear()
    monkeypatch.setattr("helper.config.get_settings", lambda: test_settings)
    monkeypatch.setattr("controllers.BaseController.get_settings", lambda: test_settings)
    monkeypatch.setattr("models.BaseDataModel.get_settings", lambda: test_settings)
    monkeypatch.setattr("stores.llm.LLMFactory.get_settings", lambda: test_settings)
    monkeypatch.setattr("stores.vectordb.VectorDbFactory.get_settings", lambda: test_settings)
    yield test_settings
    get_settings.cache_clear()


@pytest.fixture
def mock_db_session() -> AsyncMock:
    """Mock SQLAlchemy AsyncSession with sync add/add_all and async DB methods."""
    session = AsyncMock(spec=AsyncSession)
    session.add = MagicMock()
    session.add_all = MagicMock()
    session.flush = AsyncMock()
    session.refresh = AsyncMock()
    session.execute = AsyncMock()
    session.scalar = AsyncMock()
    session.commit = AsyncMock()
    session.rollback = AsyncMock()
    return session


@pytest.fixture
def sample_project() -> ProjectResponse:
    now = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
    return ProjectResponse(
        id=1,
        project_name="test-project",
        is_indexed=False,
        created_at=now,
        updated_at=now,
    )


@pytest.fixture
def sample_document() -> DocumentResponse:
    now = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
    return DocumentResponse(
        id=10,
        project_id=1,
        document_name="abc123_sample.txt",
        document_path="/tmp/abc123_sample.txt",
        document_type=DocumentTypeEnum.TXT,
        document_size=128,
        uploaded_at=now,
        updated_at=now,
        is_processed_to_chunks=False,
    )


@pytest.fixture
def sample_chunk() -> DataChunkResponse:
    return DataChunkResponse(
        id=100,
        chunk_txt="Hello RAG world.",
        chunk_metadata={"source": "sample.txt", "page": 0},
        chunk_order=1,
        chunk_project_id=1,
        chunk_document_id=10,
    )


@pytest.fixture
def mock_llm_client() -> MagicMock:
    client = MagicMock(spec=LLMInterface)
    client.embedding_size = 4
    client.embed_txt.return_value = [0.1, 0.2, 0.3, 0.4]
    client.generate_txt.return_value = "Generated answer from context."
    return client


@pytest.fixture
def mock_vectordb_client() -> AsyncMock:
    client = AsyncMock(spec=VectorDbInterface)
    client.health_check.return_value = True
    client.namespace_exists.return_value = False
    client.delete_namespace.return_value = 0
    client.upsert.return_value = 1
    client.delete.return_value = 0
    client.search.return_value = []
    return client


@pytest.fixture
async def async_client(test_settings):
    """Async HTTP client bound to FastAPI app with clean dependency overrides."""
    app.dependency_overrides[get_settings] = lambda: test_settings
    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client
    app.dependency_overrides.clear()
