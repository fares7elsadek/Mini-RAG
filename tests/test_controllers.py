import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.documents import Document as LangChainDocument

from controllers.BaseController import BaseController
from controllers.DataController import DataController
from controllers.NLPController import NLPController
from controllers.ProcessController import ProcessController
from controllers.ProjectController import ProjectController
from core.exceptions import FileProcessingException, NotFoundException
from models import ResponseSignal
from models.enums.DataBaseEnum import DocumentTypeEnum
from models.schemas.schemas import ProjectCreate
from stores.vectordb.dtos.RetrievedDocument import RetrievedDocument


class TestBaseController:
    def test_generate_random_string_length_and_uniqueness(self):
        ctrl = BaseController()
        s1 = ctrl.generate_random_string(16)
        s2 = ctrl.generate_random_string(16)
        assert len(s1) == 16
        assert len(s2) == 16
        assert s1 != s2

    @pytest.mark.parametrize("valid_value", ["project_1", "abc-XYZ-123", "42"])
    def test_sanitize_path_component_valid(self, valid_value):
        assert BaseController.sanitize_path_component(valid_value) == valid_value

    @pytest.mark.parametrize("bad_value", ["../etc", "a/b", "a\\b", "has space", "", "proj.1"])
    def test_sanitize_path_component_rejects_unsafe(self, bad_value):
        with pytest.raises(ValueError, match="Invalid path component"):
            BaseController.sanitize_path_component(bad_value)

    def test_get_database_path_creates_directory(self, tmp_path):
        ctrl = BaseController()
        ctrl.database_dir = str(tmp_path)
        db_path = ctrl.get_database_path("qdrant_local")
        assert os.path.isdir(db_path)
        assert db_path == os.path.join(str(tmp_path), "qdrant_local")


class TestProjectController:
    @pytest.mark.anyio
    async def test_delegates_crud_to_project_model(self, mock_db_session, sample_project):
        ctrl = ProjectController(db_client=mock_db_session)
        ctrl.project_model = AsyncMock()
        ctrl.project_model.create_project.return_value = sample_project
        ctrl.project_model.get_project.return_value = sample_project
        ctrl.project_model.delete_project.return_value = True
        ctrl.project_model.get_all_projects.return_value = ([sample_project], 1)

        payload = ProjectCreate(project_name="test-project")
        assert await ctrl.create_project(payload) == sample_project
        assert await ctrl.get_project(1) == sample_project
        assert await ctrl.delete_project(1) is True
        assert await ctrl.get_all_projects(page=1, size=5) == ([sample_project], 1)


class TestDataController:
    def _make_upload(self, content_type="text/plain", filename="notes.txt", size=100):
        return SimpleNamespace(content_type=content_type, filename=filename, size=size)

    def test_validate_uploaded_file_valid(self):
        ctrl = DataController()
        valid, msg = ctrl.validate_uploaded_file(self._make_upload())
        assert valid is True
        assert msg == ResponseSignal.FILE_VALIDATED_SUCCESSFULLY.value

        # Case-insensitive extension + size=None allowed
        valid_pdf, _ = ctrl.validate_uploaded_file(
            self._make_upload(content_type="application/pdf", filename="REPORT.PDF", size=None)
        )
        assert valid_pdf is True

    def test_validate_uploaded_file_rejects_invalid_type_ext_and_size(self):
        ctrl = DataController()

        # Disallowed MIME
        valid, msg = ctrl.validate_uploaded_file(
            self._make_upload(content_type="image/png", filename="img.png")
        )
        assert (valid, msg) == (False, ResponseSignal.FILE_TYPE_NOT_SUPPORTED.value)

        # Missing extension
        valid, msg = ctrl.validate_uploaded_file(self._make_upload(filename="README"))
        assert (valid, msg) == (False, ResponseSignal.FILE_TYPE_NOT_SUPPORTED.value)

        # Disallowed extension with allowed MIME
        valid, msg = ctrl.validate_uploaded_file(self._make_upload(filename="script.exe"))
        assert (valid, msg) == (False, ResponseSignal.FILE_TYPE_NOT_SUPPORTED.value)

        # Oversized (> 5 MB from test_settings)
        oversized = 6 * 1024 * 1024
        valid, msg = ctrl.validate_uploaded_file(self._make_upload(size=oversized))
        assert (valid, msg) == (False, ResponseSignal.FILE_SIZE_EXCEEDED.value)

    def test_get_unique_file_name_handles_sanitization_and_collision(self, tmp_path, monkeypatch):
        ctrl = DataController()
        monkeypatch.setattr(ProjectController, "get_project_path", lambda project_id: str(tmp_path))

        # Pre-create a colliding file so the retry loop runs once
        existing = tmp_path / "dup123_myreport.txt"
        existing.write_text("already here", encoding="utf-8")

        tokens = iter(["dup123", "uniq456"])
        monkeypatch.setattr(ctrl, "generate_random_string", lambda length=12: next(tokens))

        full_path, file_id = ctrl.get_unique_file_name("my report!@#.txt", project_id="1")
        assert file_id == "uniq456_myreport.txt"
        assert full_path == os.path.join(str(tmp_path), "uniq456_myreport.txt")

    def test_get_unique_file_name_rejects_path_traversal(self):
        ctrl = DataController()
        with pytest.raises(ValueError, match="Invalid path component"):
            ctrl.get_unique_file_name("doc.txt", project_id="../evil")

    def test_remove_special_characters(self):
        assert DataController._remove_special_characters("my file (v1)!.pdf") == "myfilev1.pdf"

    def test_remove_file_existing_missing_and_oserror(self, tmp_path):
        f = tmp_path / "temp.txt"
        f.write_text("bye", encoding="utf-8")

        assert DataController._remove_file(str(f)) is True
        assert not f.exists()
        assert DataController._remove_file(str(f)) is False

        with patch("controllers.DataController.os.path.exists", return_value=True), patch(
            "controllers.DataController.os.remove", side_effect=OSError("locked")
        ):
            assert DataController._remove_file(str(f)) is False


class TestProcessController:
    @pytest.fixture
    def process_ctrl(self, tmp_path, monkeypatch):
        monkeypatch.setattr(ProjectController, "get_project_path", lambda project_id: str(tmp_path))
        return ProcessController(project_id="1")

    def test_get_file_extension_and_type(self, process_ctrl):
        assert process_ctrl.get_file_extension("abc_doc.pdf") == ".pdf"
        assert process_ctrl.get_file_type("abc_doc.pdf") == DocumentTypeEnum.PDF
        assert process_ctrl.get_file_type("ABC_DOC.TXT") == DocumentTypeEnum.TXT

        with pytest.raises(FileProcessingException):
            process_ctrl.get_file_type("sheet.xlsx")

    def test_get_file_size(self, process_ctrl, tmp_path):
        f = tmp_path / "data.txt"
        f.write_bytes(b"1234567890")
        assert process_ctrl.get_file_size(str(f)) == 10

        with pytest.raises(NotFoundException):
            process_ctrl.get_file_size(str(tmp_path / "missing.txt"))

    def test_get_file_loader_and_content(self, process_ctrl, tmp_path):
        txt_file = tmp_path / "hello.txt"
        txt_file.write_text("Mini-RAG test content.", encoding="utf-8")

        txt_doc = SimpleNamespace(document_name="hello.txt", document_path=str(txt_file))
        docs = process_ctrl.get_file_content(txt_doc)
        assert len(docs) == 1
        assert "Mini-RAG test content." in docs[0].page_content

        pdf_doc = SimpleNamespace(document_name="report.pdf", document_path=str(tmp_path / "report.pdf"))
        with patch("controllers.ProcessController.PyMuPDFLoader") as mock_pdf_loader:
            process_ctrl.get_file_loader(pdf_doc)
            mock_pdf_loader.assert_called_once_with(file_path=pdf_doc.document_path)

        bad_doc = SimpleNamespace(document_name="bad.csv", document_path="/tmp/bad.csv")
        with pytest.raises(FileProcessingException):
            process_ctrl.get_file_loader(bad_doc)

    def test_process_file_content_splits_and_preserves_metadata(self, process_ctrl):
        raw_docs = [
            LangChainDocument(page_content="A" * 120, metadata={"source": "a.txt", "page": 1}),
            LangChainDocument(page_content="B" * 80, metadata={"source": "a.txt", "page": 2}),
        ]
        chunks = process_ctrl.process_file_content(
            file_content=raw_docs,
            file_id="1",
            chunk_size=50,
            overlap=10,
        )
        assert len(chunks) > 2
        assert all(len(c.page_content) <= 50 for c in chunks)
        assert chunks[0].metadata["source"] == "a.txt"
        assert chunks[-1].metadata["page"] == 2


class TestNLPController:
    @pytest.fixture
    def nlp_ctrl(self, mock_vectordb_client, mock_llm_client):
        chunk_model = AsyncMock()
        return NLPController(
            vector_db_client=mock_vectordb_client,
            llm_embedding_model_client=mock_llm_client,
            llm_generation_model_client=mock_llm_client,
            data_chunk_model=chunk_model,
            project_id=42,
        )

    def test_get_namespace(self, nlp_ctrl):
        assert nlp_ctrl.get_namespace() == "project_42"

    @pytest.mark.anyio
    async def test_ensure_namespace(self, nlp_ctrl, mock_vectordb_client):
        await nlp_ctrl.ensure_namespace()
        mock_vectordb_client.ensure_namespace.assert_awaited_once_with(
            namespace="project_42",
            dimension=4,
        )

    @pytest.mark.anyio
    async def test_index_project_documents_empty_and_happy_path(
        self, nlp_ctrl, sample_document, sample_chunk, mock_llm_client, mock_vectordb_client
    ):
        from stores.vectordb.dtos.VectorRecord import VectorRecord, make_record_id

        nlp_ctrl.data_chunk_model.get_chunks_by_document_id.return_value = []
        assert await nlp_ctrl.index_project_documents([sample_document]) == (False, 0, 0)
        mock_vectordb_client.upsert.assert_not_awaited()

        nlp_ctrl.data_chunk_model.get_chunks_by_document_id.return_value = [sample_chunk]
        success, no_docs, no_chunks = await nlp_ctrl.index_project_documents([sample_document])
        assert (success, no_docs, no_chunks) == (True, 1, 1)
        mock_llm_client.embed_txt.assert_called_once_with(txt=sample_chunk.chunk_txt)

        expected_record = VectorRecord(
            id=make_record_id("project_42", sample_chunk.id),
            vector=[0.1, 0.2, 0.3, 0.4],
            text=sample_chunk.chunk_txt,
            metadata=sample_chunk.chunk_metadata,
            chunk_id=sample_chunk.id,
            document_id=sample_chunk.chunk_document_id,
        )
        mock_vectordb_client.upsert.assert_awaited_once_with(
            namespace="project_42",
            records=[expected_record],
        )

    @pytest.mark.anyio
    async def test_search_in_vectordb(self, nlp_ctrl, mock_llm_client, mock_vectordb_client):
        mock_llm_client.embed_txt.return_value = []
        assert await nlp_ctrl.search_in_vectordb("query", limit=3) == []

        mock_llm_client.embed_txt.return_value = [0.5, 0.5, 0.5, 0.5]
        expected = [RetrievedDocument(id="rec-1", text="hit", score=0.9)]
        mock_vectordb_client.search.return_value = expected

        res = await nlp_ctrl.search_in_vectordb("query", limit=3)
        assert res == expected
        mock_vectordb_client.search.assert_awaited_once_with(
            namespace="project_42",
            query_vector=[0.5, 0.5, 0.5, 0.5],
            top_k=3,
            metadata_filter=None,
            score_threshold=None,
        )

    def test_build_rag_prompt(self, nlp_ctrl):
        assert nlp_ctrl.build_rag_prompt(chunks=[], question="Q?") is None

        prompt = nlp_ctrl.build_rag_prompt(chunks=["First fact", "Second fact"], question="What happened?")
        assert "[Chunk 1]\nFirst fact" in prompt
        assert "[Chunk 2]\nSecond fact" in prompt
        assert "What happened?" in prompt

    @pytest.mark.anyio
    async def test_get_llm_answer_happy_and_empty_retrieval(
        self, nlp_ctrl, mock_vectordb_client, mock_llm_client
    ):
        # No retrieved docs -> returns None without calling generation
        mock_vectordb_client.search.return_value = []
        assert await nlp_ctrl.get_llm_answer("What is RAG?") is None
        mock_llm_client.generate_txt.assert_not_called()

        # Happy path
        mock_vectordb_client.search.return_value = [
            RetrievedDocument(
                id="rec-2",
                text="RAG stands for Retrieval-Augmented Generation.",
                score=0.98,
            )
        ]
        answer = await nlp_ctrl.get_llm_answer("What is RAG?")
        assert answer == "Generated answer from context."
        mock_llm_client.generate_txt.assert_called_once()
