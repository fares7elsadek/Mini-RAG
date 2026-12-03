import json
import logging
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from pydantic import ValidationError

from app import app, lifespan
from core import dependencies
from core.exceptions import (
    AppException,
    DuplicateException,
    FileProcessingException,
    NotFoundException,
    ValidationException,
    app_exception_handler,
)
from core.logging_config import setup_logging
from helper.config import Settings, get_settings
from tests.conftest import make_test_settings


class TestConfig:
    def test_settings_valid_construction(self):
        settings = make_test_settings(APP_NAME="CustomApp", FILE_MAX_SIZE_IN_MB=25)
        assert settings.APP_NAME == "CustomApp"
        assert settings.FILE_MAX_SIZE_IN_MB == 25
        assert settings.FILE_ALLOWED_EXTENSIONS == ["txt", "pdf"]

    def test_settings_missing_required_field_raises(self):
        with pytest.raises(ValidationError):
            Settings(_env_file=None, APP_NAME="Incomplete")

    def test_get_settings_is_cached(self):
        get_settings.cache_clear()
        with patch("helper.config.Settings", side_effect=lambda: make_test_settings()) as mock_cls:
            s1 = get_settings()
            s2 = get_settings()
            assert s1 is s2
            mock_cls.assert_called_once()
        get_settings.cache_clear()


class TestExceptions:
    def test_app_exception_fields(self):
        exc = AppException(status_code=418, message="I am a teapot")
        assert exc.status_code == 418
        assert exc.message == "I am a teapot"
        assert str(exc) == "I am a teapot"

    def test_not_found_exception(self):
        exc = NotFoundException("Project", 42)
        assert exc.status_code == 404
        assert exc.message == "Project '42' not found."

    def test_validation_exception(self):
        exc = ValidationException("Invalid input")
        assert exc.status_code == 422
        assert exc.message == "Invalid input"

    def test_file_processing_exception(self):
        exc = FileProcessingException("Unsupported file")
        assert exc.status_code == 400
        assert exc.message == "Unsupported file"

    def test_duplicate_exception(self):
        exc = DuplicateException("Document", "doc.pdf")
        assert exc.status_code == 409
        assert exc.message == "Document 'doc.pdf' already exists."

    @pytest.mark.anyio
    async def test_app_exception_handler_returns_json(self):
        exc = NotFoundException("Project", 7)
        response = await app_exception_handler(MagicMock(), exc)
        assert response.status_code == 404
        assert json.loads(response.body) == {"error": "Project '7' not found."}


class TestLoggingConfig:
    def test_setup_logging_sets_levels(self):
        setup_logging("DEBUG")
        assert logging.getLogger().level == logging.DEBUG
        assert logging.getLogger("pymongo").level == logging.WARNING
        assert logging.getLogger("motor").level == logging.WARNING
        assert logging.getLogger("uvicorn.access").level == logging.WARNING

    def test_setup_logging_invalid_level_defaults_to_info(self):
        setup_logging("NOT_A_REAL_LEVEL")
        assert logging.getLogger().level == logging.INFO


class TestDependencies:
    @pytest.mark.anyio
    async def test_get_db_commits_on_success(self, mock_db_session):
        @asynccontextmanager
        async def fake_session_cm():
            yield mock_db_session

        request = MagicMock()
        request.app.sessiondb_local = fake_session_cm

        gen = dependencies.get_db(request)
        db = await anext(gen)
        assert db is mock_db_session

        with pytest.raises(StopAsyncIteration):
            await anext(gen)

        mock_db_session.commit.assert_awaited_once()
        mock_db_session.rollback.assert_not_awaited()

    @pytest.mark.anyio
    async def test_get_db_rolls_back_on_exception(self, mock_db_session):
        @asynccontextmanager
        async def fake_session_cm():
            yield mock_db_session

        request = MagicMock()
        request.app.sessiondb_local = fake_session_cm

        gen = dependencies.get_db(request)
        await anext(gen)

        with pytest.raises(RuntimeError, match="boom"):
            await gen.athrow(RuntimeError("boom"))

        mock_db_session.rollback.assert_awaited_once()
        mock_db_session.commit.assert_not_awaited()

    def test_request_app_state_getters(self, mock_db_session, mock_vectordb_client, mock_llm_client):
        request = MagicMock()
        request.app.vectordb_client = mock_vectordb_client
        request.app.embedding_model = mock_llm_client
        request.app.generation_model = mock_llm_client

        assert dependencies.get_vecdb(request) is mock_vectordb_client
        assert dependencies.get_embedding_llm_model(request) is mock_llm_client
        assert dependencies.get_generation_llm_model(request) is mock_llm_client

        nlp_ctrl = dependencies.get_nlp_controller(request, project_id=5, db=mock_db_session)
        assert nlp_ctrl.project_id == 5
        assert nlp_ctrl.vector_db_client is mock_vectordb_client

        assert dependencies.get_project_controller(mock_db_session).project_model.db_client is mock_db_session
        assert dependencies.get_document_model(mock_db_session).db_client is mock_db_session
        assert dependencies.get_project_model(mock_db_session).db_client is mock_db_session
        assert dependencies.get_datachunk_model(mock_db_session).db_client is mock_db_session


class TestAppAndLifespan:
    @pytest.mark.anyio
    async def test_health_endpoint(self, async_client):
        response = await async_client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "healthy"}

    @pytest.mark.anyio
    async def test_lifespan_startup_and_shutdown(self, test_settings):
        test_app = FastAPI()

        mock_conn = AsyncMock()
        mock_conn.run_sync = AsyncMock()

        @asynccontextmanager
        async def fake_begin():
            yield mock_conn

        mock_engine = MagicMock()
        mock_engine.begin = fake_begin
        mock_engine.dispose = AsyncMock()

        mock_gen_llm = MagicMock()
        mock_emb_llm = MagicMock()
        mock_llm_factory = MagicMock()
        mock_llm_factory.create.side_effect = [mock_gen_llm, mock_emb_llm]

        mock_vecdb = MagicMock()
        mock_vecdb_factory = MagicMock()
        mock_vecdb_factory.create.return_value = mock_vecdb

        with (
            patch("app.get_settings", return_value=test_settings),
            patch("app.setup_logging") as mock_setup_logging,
            patch("app.create_async_engine", return_value=mock_engine),
            patch("app.async_sessionmaker", return_value="sessionmaker_sentinel"),
            patch("app.LLMFactory", return_value=mock_llm_factory),
            patch("app.VectorDbFactory", return_value=mock_vecdb_factory),
        ):
            async with lifespan(test_app):
                mock_setup_logging.assert_called_once()
                assert test_app.sessiondb_local == "sessionmaker_sentinel"
                assert test_app.generation_model is mock_gen_llm
                assert test_app.embedding_model is mock_emb_llm
                assert test_app.vectordb_client is mock_vecdb
                mock_gen_llm.set_generation_model.assert_called_once_with(
                    model_id=test_settings.GENERATION_MODEL_ID
                )
                mock_emb_llm.set_embedding_model.assert_called_once_with(
                    model_id=test_settings.EMBEDDING_MODEL_ID,
                    embedding_size=test_settings.EMBEDDING_MODEL_SIZE,
                )
                mock_vecdb.connect.assert_called_once()
                mock_conn.run_sync.assert_awaited_once()

            mock_vecdb.disconnect.assert_called_once()
            mock_engine.dispose.assert_awaited_once()

    @pytest.mark.anyio
    @pytest.mark.parametrize(
        "setting_overrides,expected_error",
        [
            (
                {"GENERATION_BACKEND": "UNSUPPORTED_LLM"},
                "The app does not support 'UNSUPPORTED_LLM' LLM provider\\.",
            ),
            (
                {"EMBEDDING_BACKEND": "UNSUPPORTED_EMBED"},
                "The app does not support 'UNSUPPORTED_EMBED' LLM provider\\.",
            ),
            (
                {"VEC_DB_BACKEND": "UNSUPPORTED_VECDB"},
                "The app does not support 'UNSUPPORTED_VECDB' provider\\.",
            ),
        ],
    )
    async def test_lifespan_aborts_on_unsupported_provider(
        self, monkeypatch, setting_overrides, expected_error
    ):
        test_app = FastAPI()
        bad_settings = make_test_settings(**setting_overrides)
        monkeypatch.setattr("stores.llm.LLMFactory.get_settings", lambda: bad_settings)
        monkeypatch.setattr("stores.vectordb.VectorDbFactory.get_settings", lambda: bad_settings)

        mock_conn = AsyncMock()
        mock_conn.run_sync = AsyncMock()

        @asynccontextmanager
        async def fake_begin():
            yield mock_conn

        mock_engine = MagicMock()
        mock_engine.begin = fake_begin
        mock_engine.dispose = AsyncMock()

        entered_body = False

        with (
            patch("app.get_settings", return_value=bad_settings),
            patch("app.setup_logging"),
            patch("app.create_async_engine", return_value=mock_engine),
            patch("app.async_sessionmaker", return_value="sessionmaker_sentinel"),
            patch("stores.llm.providers.OpenAIProvider.OpenAI"),
            patch("stores.llm.providers.GeminiProvider.genai.Client"),
        ):
            with pytest.raises(Exception, match=expected_error):
                async with lifespan(test_app):
                    entered_body = True

        assert entered_body is False
        assert not hasattr(test_app, "vectordb_client")
        mock_engine.dispose.assert_awaited_once()
