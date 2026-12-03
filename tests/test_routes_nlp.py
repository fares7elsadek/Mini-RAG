from unittest.mock import AsyncMock

import pytest

from app import app
from core.dependencies import (
    get_document_model,
    get_nlp_controller,
    get_project_model,
)
from models import ResponseSignal
from stores.vectordb.dtos.RetrievedDocument import RetrievedDocument


class TestNLPRoutes:
    @pytest.mark.anyio
    async def test_index_project_all_branches(
        self, async_client, sample_project, sample_document
    ):
        mock_proj_model = AsyncMock()
        mock_doc_model = AsyncMock()
        mock_nlp_ctrl = AsyncMock()

        app.dependency_overrides[get_project_model] = lambda: mock_proj_model
        app.dependency_overrides[get_document_model] = lambda: mock_doc_model
        app.dependency_overrides[get_nlp_controller] = lambda: mock_nlp_ctrl

        # Project not found -> 404
        mock_proj_model.get_project.return_value = None
        assert (await async_client.post("/api/v1/nlp/index/1")).status_code == 404

        # Project already indexed -> 400
        mock_proj_model.get_project.return_value = sample_project.model_copy(update={"is_indexed": True})
        res_indexed = await async_client.post("/api/v1/nlp/index/1")
        assert res_indexed.status_code == 400
        assert res_indexed.json() == {"error": ResponseSignal.PROJECT_INDEXED_BEFORE.value}

        # No documents -> 400
        mock_proj_model.get_project.return_value = sample_project
        mock_doc_model.get_documents_by_project.return_value = []
        assert (await async_client.post("/api/v1/nlp/index/1")).status_code == 400

        # Documents exist but none processed -> 400
        mock_doc_model.get_documents_by_project.return_value = [sample_document]
        assert (await async_client.post("/api/v1/nlp/index/1")).status_code == 400

        # Happy path: only processed documents passed to index_project_documents
        processed_doc = sample_document.model_copy(update={"id": 11, "is_processed_to_chunks": True})
        mock_doc_model.get_documents_by_project.return_value = [sample_document, processed_doc]
        mock_nlp_ctrl.index_project_documents.return_value = (True, 1, 4)
        mock_proj_model.index_project.return_value = True

        res_ok = await async_client.post("/api/v1/nlp/index/1")
        assert res_ok.status_code == 200
        assert res_ok.json() == {
            "signal": ResponseSignal.PROJECT_INDEXED_SUCESSFULLY.value,
            "indexed": True,
            "no_documents": 1,
            "no_chunks": 4,
        }
        mock_nlp_ctrl.ensure_namespace.assert_awaited_once()
        mock_nlp_ctrl.index_project_documents.assert_awaited_once_with(documents=[processed_doc])

        # index_project DB update returns False -> 400
        mock_proj_model.index_project.return_value = False
        res_fail = await async_client.post("/api/v1/nlp/index/1")
        assert res_fail.status_code == 400
        assert res_fail.json() == {"error": ResponseSignal.PROJECT_INDEX_FAILED.value}

    @pytest.mark.anyio
    async def test_search_project_all_branches(self, async_client, sample_project):
        mock_proj_model = AsyncMock()
        mock_nlp_ctrl = AsyncMock()

        app.dependency_overrides[get_project_model] = lambda: mock_proj_model
        app.dependency_overrides[get_nlp_controller] = lambda: mock_nlp_ctrl

        payload = {"text": "What is Mini-RAG?", "limit": 3}

        # Missing project -> 404
        mock_proj_model.get_project.return_value = None
        assert (await async_client.post("/api/v1/nlp/search/1", json=payload)).status_code == 404

        # Not indexed -> 400
        mock_proj_model.get_project.return_value = sample_project
        res_not_idx = await async_client.post("/api/v1/nlp/search/1", json=payload)
        assert res_not_idx.status_code == 400
        assert res_not_idx.json() == {"error": ResponseSignal.PROJECT_IS_NOT_INDEXED.value}

        # Indexed, empty search result -> 400
        mock_proj_model.get_project.return_value = sample_project.model_copy(update={"is_indexed": True})
        mock_nlp_ctrl.search_in_vectordb.return_value = []
        res_empty = await async_client.post("/api/v1/nlp/search/1", json=payload)
        assert res_empty.status_code == 400
        assert res_empty.json() == {"error": ResponseSignal.PROJECT_SEARCH_FAILED.value}

        # Indexed, happy path -> 200
        mock_nlp_ctrl.search_in_vectordb.return_value = [
            RetrievedDocument(
                id="doc-1",
                text="Mini-RAG is a template.",
                score=0.92,
                metadata={"source": "readme.md"},
                chunk_id=10,
                document_id=2,
            )
        ]
        res_ok = await async_client.post("/api/v1/nlp/search/1", json=payload)
        assert res_ok.status_code == 200
        assert res_ok.json() == {
            "signal": ResponseSignal.PROJECT_SEARCH_SUCCESS.value,
            "content": [
                {
                    "id": "doc-1",
                    "text": "Mini-RAG is a template.",
                    "score": 0.92,
                    "metadata": {"source": "readme.md"},
                    "chunk_id": 10,
                    "document_id": 2,
                }
            ],
        }

        # Exception -> 400
        mock_nlp_ctrl.search_in_vectordb.side_effect = RuntimeError("vectordb down")
        res_err = await async_client.post("/api/v1/nlp/search/1", json=payload)
        assert res_err.status_code == 400
        assert res_err.json() == {"error": ResponseSignal.PROJECT_SEARCH_FAILED.value}

    @pytest.mark.anyio
    async def test_prompt_llm_all_branches(self, async_client, sample_project):
        mock_proj_model = AsyncMock()
        mock_nlp_ctrl = AsyncMock()

        app.dependency_overrides[get_project_model] = lambda: mock_proj_model
        app.dependency_overrides[get_nlp_controller] = lambda: mock_nlp_ctrl

        payload = {"prompt": "Summarize the docs"}

        # Missing project -> 404
        mock_proj_model.get_project.return_value = None
        assert (await async_client.post("/api/v1/nlp/prompt/1", json=payload)).status_code == 404

        # Not indexed -> 400
        mock_proj_model.get_project.return_value = sample_project
        res_not_idx = await async_client.post("/api/v1/nlp/prompt/1", json=payload)
        assert res_not_idx.status_code == 400
        assert res_not_idx.json() == {"error": ResponseSignal.PROJECT_IS_NOT_INDEXED.value}

        # Indexed, empty answer -> 400
        mock_proj_model.get_project.return_value = sample_project.model_copy(update={"is_indexed": True})
        mock_nlp_ctrl.get_llm_answer.return_value = None
        res_empty = await async_client.post("/api/v1/nlp/prompt/1", json=payload)
        assert res_empty.status_code == 400
        assert res_empty.json() == {"error": ResponseSignal.PROMPT_GENERATION_FAILED.value}

        # Indexed, happy path -> 200
        mock_nlp_ctrl.get_llm_answer.return_value = "Here is your summary."
        res_ok = await async_client.post("/api/v1/nlp/prompt/1", json=payload)
        assert res_ok.status_code == 200
        assert res_ok.json() == {
            "signal": ResponseSignal.PROMPT_GENERATION_SUCCESS.value,
            "content": "Here is your summary.",
        }

        # Exception -> 400
        mock_nlp_ctrl.get_llm_answer.side_effect = RuntimeError("llm timeout")
        res_err = await async_client.post("/api/v1/nlp/prompt/1", json=payload)
        assert res_err.status_code == 400
        assert res_err.json() == {"error": ResponseSignal.PROMPT_GENERATION_FAILED.value}
