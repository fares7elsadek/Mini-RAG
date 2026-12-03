from unittest.mock import AsyncMock, patch

import pytest
from sqlalchemy.exc import SQLAlchemyError

from app import app
from core.dependencies import (
    get_datachunk_model,
    get_document_model,
    get_project_controller,
    get_project_model,
    get_vecdb,
)
from models import ResponseSignal


class TestBaseRoutes:
    @pytest.mark.anyio
    async def test_info_endpoint(self, async_client, test_settings):
        res = await async_client.get("/api/v1/info")
        assert res.status_code == 200
        assert res.json() == {
            "app_name": test_settings.APP_NAME,
            "app_version": test_settings.APP_VERSION,
            "file_extensions": test_settings.FILE_ALLOWED_EXTENSIONS,
            "allowed_size": test_settings.FILE_MAX_SIZE_IN_MB,
        }


class TestProjectRoutes:
    @pytest.mark.anyio
    async def test_create_project_success_and_none(self, async_client, sample_project):
        mock_ctrl = AsyncMock()
        mock_ctrl.create_project.return_value = sample_project
        app.dependency_overrides[get_project_controller] = lambda: mock_ctrl

        res = await async_client.post("/api/v1/project", json={"project_name": "test-project"})
        assert res.status_code == 201
        body = res.json()
        assert body["signal"] == ResponseSignal.PROJECT_CREATION_SUCCESS.value
        assert body["project"]["id"] == sample_project.id

        mock_ctrl.create_project.return_value = None
        res_404 = await async_client.post("/api/v1/project", json={"project_name": "missing"})
        assert res_404.status_code == 404

    @pytest.mark.anyio
    async def test_create_project_validation_error(self, async_client):
        mock_ctrl = AsyncMock()
        app.dependency_overrides[get_project_controller] = lambda: mock_ctrl

        res = await async_client.post("/api/v1/project", json={"project_name": ""})
        assert res.status_code == 422

    @pytest.mark.anyio
    async def test_get_project_success_not_found_and_validation(self, async_client, sample_project):
        mock_ctrl = AsyncMock()
        mock_ctrl.get_project.return_value = sample_project
        app.dependency_overrides[get_project_controller] = lambda: mock_ctrl

        res = await async_client.get("/api/v1/project", params={"project_id": 1})
        assert res.status_code == 200
        assert res.json()["project"]["project_name"] == "test-project"

        mock_ctrl.get_project.return_value = None
        res_404 = await async_client.get("/api/v1/project", params={"project_id": 99})
        assert res_404.status_code == 404

        res_422 = await async_client.get("/api/v1/project", params={"project_id": 0})
        assert res_422.status_code == 422

    @pytest.mark.anyio
    async def test_get_all_projects(self, async_client, sample_project):
        mock_ctrl = AsyncMock()
        mock_ctrl.get_all_projects.return_value = ([sample_project], 2)
        app.dependency_overrides[get_project_controller] = lambda: mock_ctrl

        res = await async_client.get("/api/v1/project/all", params={"page": 1, "size": 5})
        assert res.status_code == 200
        body = res.json()
        assert len(body["projects"]) == 1
        assert body["pages"] == 2

        res_bad = await async_client.get("/api/v1/project/all", params={"page": 0, "size": 5})
        assert res_bad.status_code == 422

    @pytest.mark.anyio
    async def test_delete_project_success_not_found_and_db_error(
        self, async_client, sample_document, mock_vectordb_client
    ):
        mock_project_model = AsyncMock()
        mock_doc_model = AsyncMock()
        mock_chunk_model = AsyncMock()

        mock_doc_model.get_documents_by_project.return_value = [sample_document]
        mock_chunk_model.delete_chunks_by_project_id.return_value = 3
        mock_doc_model.delete_documents_by_project.return_value = 1
        mock_project_model.delete_project.return_value = True

        app.dependency_overrides[get_project_model] = lambda: mock_project_model
        app.dependency_overrides[get_document_model] = lambda: mock_doc_model
        app.dependency_overrides[get_datachunk_model] = lambda: mock_chunk_model
        app.dependency_overrides[get_vecdb] = lambda: mock_vectordb_client

        with patch("routes.project.DataController._remove_file", return_value=True) as mock_rm:
            res = await async_client.delete("/api/v1/project", params={"project_id": 1})
            assert res.status_code == 200
            assert res.json() == {
                "signal": ResponseSignal.PROJECT_DELETION_SUCCESS.value,
                "deleted": True,
                "no_documents": 1,
                "no_chunks": 3,
            }
            mock_vectordb_client.delete_namespace.assert_awaited_once_with("project_1")
            mock_rm.assert_called_once_with(sample_document.document_path)

        # Project not found
        mock_project_model.delete_project.return_value = False
        res_404 = await async_client.delete("/api/v1/project", params={"project_id": 99})
        assert res_404.status_code == 404

        # SQLAlchemy error -> 500
        mock_doc_model.get_documents_by_project.side_effect = SQLAlchemyError("db fail")
        res_500 = await async_client.delete("/api/v1/project", params={"project_id": 1})
        assert res_500.status_code == 500
        assert res_500.json() == {"error": ResponseSignal.PROJECT_DELETION_FAILED.value}
