from unittest.mock import AsyncMock, patch

import pytest
from langchain_core.documents import Document as LangChainDocument
from sqlalchemy.exc import SQLAlchemyError

from app import app
from controllers.ProjectController import ProjectController
from core.dependencies import (
    get_datachunk_model,
    get_db,
    get_document_model,
    get_project_controller,
)
from models import ResponseSignal


class TestDataRoutes:
    @pytest.mark.anyio
    async def test_upload_data_success(
        self, async_client, sample_project, sample_document, tmp_path, monkeypatch
    ):
        mock_proj_ctrl = AsyncMock()
        mock_proj_ctrl.get_project.return_value = sample_project
        mock_doc_model = AsyncMock()
        mock_doc_model.create_document.return_value = sample_document

        app.dependency_overrides[get_project_controller] = lambda: mock_proj_ctrl
        app.dependency_overrides[get_document_model] = lambda: mock_doc_model
        monkeypatch.setattr(ProjectController, "get_project_path", lambda project_id: str(tmp_path))

        res = await async_client.post(
            "/api/v1/data/upload/1",
            files={"file": ("notes.txt", b"hello rag content", "text/plain")},
        )
        assert res.status_code == 201
        body = res.json()
        assert body["signal"] == ResponseSignal.FILE_UPLOADED_SUCCESSFULLY.value
        assert body["document"]["id"] == sample_document.id
        mock_doc_model.create_document.assert_awaited_once()

    @pytest.mark.anyio
    async def test_upload_data_project_not_found_and_invalid_file(
        self, async_client, sample_project
    ):
        mock_proj_ctrl = AsyncMock()
        mock_doc_model = AsyncMock()
        app.dependency_overrides[get_project_controller] = lambda: mock_proj_ctrl
        app.dependency_overrides[get_document_model] = lambda: mock_doc_model

        mock_proj_ctrl.get_project.return_value = None
        res_404 = await async_client.post(
            "/api/v1/data/upload/999",
            files={"file": ("notes.txt", b"abc", "text/plain")},
        )
        assert res_404.status_code == 404

        mock_proj_ctrl.get_project.return_value = sample_project
        res_422 = await async_client.post(
            "/api/v1/data/upload/1",
            files={"file": ("image.png", b"pngbytes", "image/png")},
        )
        assert res_422.status_code == 422

    @pytest.mark.anyio
    async def test_upload_data_disk_write_error(
        self, async_client, sample_project, tmp_path, monkeypatch
    ):
        mock_proj_ctrl = AsyncMock()
        mock_proj_ctrl.get_project.return_value = sample_project
        app.dependency_overrides[get_project_controller] = lambda: mock_proj_ctrl
        app.dependency_overrides[get_document_model] = lambda: AsyncMock()
        monkeypatch.setattr(ProjectController, "get_project_path", lambda project_id: str(tmp_path))

        with patch("routes.data.aiofiles.open", side_effect=OSError("disk full")):
            res = await async_client.post(
                "/api/v1/data/upload/1",
                files={"file": ("notes.txt", b"hello", "text/plain")},
            )
            assert res.status_code == 500
            assert res.json() == {"error": ResponseSignal.FILE_UPLOADED_FAILED.value}

    @pytest.mark.anyio
    async def test_process_data_success_and_error_branches(
        self, async_client, sample_project, sample_document, mock_db_session, tmp_path, monkeypatch
    ):
        mock_proj_ctrl = AsyncMock()
        mock_doc_model = AsyncMock()
        mock_chunk_model = AsyncMock()

        app.dependency_overrides[get_project_controller] = lambda: mock_proj_ctrl
        app.dependency_overrides[get_document_model] = lambda: mock_doc_model
        app.dependency_overrides[get_datachunk_model] = lambda: mock_chunk_model
        app.dependency_overrides[get_db] = lambda: mock_db_session
        monkeypatch.setattr(ProjectController, "get_project_path", lambda project_id: str(tmp_path))

        payload = {"file_id": 10, "chunk_size": 50, "overlap_size": 10}

        # Missing project -> 404
        mock_proj_ctrl.get_project.return_value = None
        assert (await async_client.post("/api/v1/data/process/1", json=payload)).status_code == 404

        # Missing document -> 404
        mock_proj_ctrl.get_project.return_value = sample_project
        mock_doc_model.get_document.return_value = None
        assert (await async_client.post("/api/v1/data/process/1", json=payload)).status_code == 404

        # Document belongs to different project -> 422
        other_proj_doc = sample_document.model_copy(update={"project_id": 999})
        mock_doc_model.get_document.return_value = other_proj_doc
        assert (await async_client.post("/api/v1/data/process/1", json=payload)).status_code == 422

        # Document already processed -> 422
        already_processed = sample_document.model_copy(update={"is_processed_to_chunks": True})
        mock_doc_model.get_document.return_value = already_processed
        assert (await async_client.post("/api/v1/data/process/1", json=payload)).status_code == 422

        # Empty chunks -> 400
        mock_doc_model.get_document.return_value = sample_document
        with (
            patch("routes.data.ProcessController.get_file_content", return_value=[]),
            patch("routes.data.ProcessController.process_file_content", return_value=[]),
        ):
            res_400 = await async_client.post("/api/v1/data/process/1", json=payload)
            assert res_400.status_code == 400

        # Happy path -> 200
        fake_chunks = [
            LangChainDocument(page_content="Chunk 1", metadata={"page": 0}),
            LangChainDocument(page_content="Chunk 2", metadata={"page": 0}),
        ]
        mock_chunk_model.insert_many_chunks.return_value = 2
        with (
            patch("routes.data.ProcessController.get_file_content", return_value=fake_chunks),
            patch("routes.data.ProcessController.process_file_content", return_value=fake_chunks),
        ):
            res_200 = await async_client.post("/api/v1/data/process/1", json=payload)
            assert res_200.status_code == 200
            assert res_200.json() == {
                "signal": ResponseSignal.FILE_PROCESSING_SUCCESSFUL.value,
                "number_of_chunks": 2,
            }
            mock_doc_model.process_document.assert_awaited_once_with(document_id=sample_document.id)

        # SQLAlchemyError during persistence -> 500
        mock_chunk_model.insert_many_chunks.side_effect = SQLAlchemyError("insert failed")
        with (
            patch("routes.data.ProcessController.get_file_content", return_value=fake_chunks),
            patch("routes.data.ProcessController.process_file_content", return_value=fake_chunks),
        ):
            res_500 = await async_client.post("/api/v1/data/process/1", json=payload)
            assert res_500.status_code == 500
            assert res_500.json() == {"error": ResponseSignal.FILE_PROCESSING_FAILED.value}


class TestDocumentRoutes:
    @pytest.mark.anyio
    async def test_get_document_all_and_by_project(self, async_client, sample_document):
        mock_doc_model = AsyncMock()
        mock_doc_model.get_document.return_value = sample_document
        mock_doc_model.get_all_documents.return_value = ([sample_document], 1)
        mock_doc_model.get_documents_by_project.return_value = [sample_document]
        app.dependency_overrides[get_document_model] = lambda: mock_doc_model

        res = await async_client.get("/api/v1/document", params={"document_id": 10})
        assert res.status_code == 200
        assert res.json()["document"]["id"] == 10

        mock_doc_model.get_document.return_value = None
        assert (await async_client.get("/api/v1/document", params={"document_id": 999})).status_code == 404

        res_all = await async_client.get("/api/v1/document/all", params={"page": 1, "size": 10})
        assert res_all.status_code == 200
        assert res_all.json()["pages"] == 1

        res_proj = await async_client.get("/api/v1/document/project/1")
        assert res_proj.status_code == 200
        assert len(res_proj.json()["documents"]) == 1

    @pytest.mark.anyio
    async def test_delete_document_success_not_found_and_db_error(
        self, async_client, sample_document, mock_db_session
    ):
        mock_doc_model = AsyncMock()
        mock_chunk_model = AsyncMock()
        app.dependency_overrides[get_document_model] = lambda: mock_doc_model
        app.dependency_overrides[get_datachunk_model] = lambda: mock_chunk_model
        app.dependency_overrides[get_db] = lambda: mock_db_session

        # Missing document -> 404
        mock_doc_model.get_document.return_value = None
        assert (await async_client.delete("/api/v1/document", params={"document_id": 10})).status_code == 404

        # Happy path -> 200
        mock_doc_model.get_document.return_value = sample_document
        mock_chunk_model.delete_chunks_by_document_id.return_value = 5
        mock_doc_model.delete_document.return_value = True

        with patch("routes.document.DataController._remove_file", return_value=True) as mock_rm:
            res = await async_client.delete("/api/v1/document", params={"document_id": 10})
            assert res.status_code == 200
            assert res.json() == {
                "signal": ResponseSignal.DOCUMENT_DELETION_SUCCESS.value,
                "deleted": True,
                "no_chunks": 5,
            }
            mock_rm.assert_called_once_with(sample_document.document_path)

        # delete_document returns False -> 404
        mock_doc_model.delete_document.return_value = False
        assert (await async_client.delete("/api/v1/document", params={"document_id": 10})).status_code == 404

        # SQLAlchemyError -> 500
        mock_chunk_model.delete_chunks_by_document_id.side_effect = SQLAlchemyError("db fail")
        res_500 = await async_client.delete("/api/v1/document", params={"document_id": 10})
        assert res_500.status_code == 500
        assert res_500.json() == {"error": ResponseSignal.DOCUMENT_DELETION_FAILED.value}
