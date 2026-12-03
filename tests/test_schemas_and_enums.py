from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from models.enums.DataBaseEnum import DataBaseEnum, DocumentTypeEnum
from models.enums.ProcessingEnum import ProcessingEnum
from models.enums.ResponseEnum import ResponseSignal
from models.schemas.schemas import (
    DataChunkCreate,
    DataChunkDetailResponse,
    DataChunkResponse,
    DocumentCreate,
    DocumentDetailResponse,
    DocumentResponse,
    DocumentUpdate,
    ProjectCreate,
    ProjectResponse,
    ProjectUpdate,
)
from routes.schemas.data import ProcessRequest
from routes.schemas.nlp import QuestionRequest, SearchRequest
from stores.llm.LLMEnum import GeminiEnums, LLMEnums, OpenAIEnums
from stores.vectordb.dtos.RetrievedDocument import RetrievedDocument
from stores.vectordb.VectorDBEnum import DistanceMethodEnums, VectorDbEnums


class TestModelSchemas:
    def test_project_create_validation(self):
        p = ProjectCreate(project_name="My RAG Project")
        assert p.project_name == "My RAG Project"

        with pytest.raises(ValidationError):
            ProjectCreate(project_name="")

        with pytest.raises(ValidationError):
            ProjectCreate(project_name="x" * 256)

    def test_project_update_optional_and_bounds(self):
        assert ProjectUpdate().project_name is None
        assert ProjectUpdate(project_name="New").project_name == "New"
        with pytest.raises(ValidationError):
            ProjectUpdate(project_name="")

    def test_project_response_from_attributes(self):
        now = datetime.now(UTC)
        orm_obj = SimpleNamespace(
            id=1,
            project_name="demo",
            is_indexed=True,
            created_at=now,
            updated_at=now,
        )
        res = ProjectResponse.model_validate(orm_obj)
        assert res.id == 1
        assert res.is_indexed is True

    def test_document_create_validation(self):
        doc = DocumentCreate(
            project_id=1,
            document_name="notes.txt",
            document_path="/tmp/notes.txt",
            document_type=DocumentTypeEnum.TXT,
            document_size=0,
        )
        assert doc.document_type == DocumentTypeEnum.TXT

        with pytest.raises(ValidationError):
            DocumentCreate(
                project_id=0,
                document_name="notes.txt",
                document_path="/tmp/notes.txt",
                document_type=DocumentTypeEnum.TXT,
                document_size=10,
            )

        with pytest.raises(ValidationError):
            DocumentCreate(
                project_id=1,
                document_name="notes.txt",
                document_path="/tmp/notes.txt",
                document_type=DocumentTypeEnum.TXT,
                document_size=-1,
            )

    def test_document_update_optional(self):
        assert DocumentUpdate().document_name is None
        with pytest.raises(ValidationError):
            DocumentUpdate(document_name="")

    def test_datachunk_create_defaults_and_validation(self):
        chunk = DataChunkCreate(
            chunk_txt="Some chunk text",
            chunk_order=0,
            chunk_project_id=1,
            chunk_document_id=2,
        )
        assert chunk.chunk_metadata == {}

        with pytest.raises(ValidationError):
            DataChunkCreate(
                chunk_txt="",
                chunk_order=0,
                chunk_project_id=1,
                chunk_document_id=2,
            )

        with pytest.raises(ValidationError):
            DataChunkCreate(
                chunk_txt="text",
                chunk_order=-1,
                chunk_project_id=1,
                chunk_document_id=2,
            )

    def test_detail_responses_composition(self, sample_project, sample_document, sample_chunk):
        doc_detail = DocumentDetailResponse(
            **sample_document.model_dump(),
            project=sample_project,
        )
        chunk_detail = DataChunkDetailResponse(
            **sample_chunk.model_dump(),
            document=doc_detail,
            project=sample_project,
        )
        assert chunk_detail.project.id == sample_project.id
        assert chunk_detail.document.id == sample_document.id


class TestRouteSchemasAndDTOs:
    def test_process_request_defaults_and_bounds(self):
        req = ProcessRequest(file_id=5)
        assert req.chunk_size == 100
        assert req.overlap_size == 20
        assert req.do_reset is False

        with pytest.raises(ValidationError):
            ProcessRequest(file_id=5, chunk_size=0)

        with pytest.raises(ValidationError):
            ProcessRequest(file_id=5, chunk_size=10001)

        with pytest.raises(ValidationError):
            ProcessRequest(file_id=5, overlap_size=-1)

    def test_search_and_question_request_validation(self):
        search = SearchRequest(text="What is RAG?")
        assert search.limit == 5

        with pytest.raises(ValidationError):
            SearchRequest(text="query", limit=0)

        with pytest.raises(ValidationError):
            SearchRequest(text="query", limit=11)

        q = QuestionRequest(prompt="Explain embeddings")
        assert q.prompt == "Explain embeddings"

    def test_retrieved_document_dto(self):
        from stores.vectordb.dtos.VectorRecord import VectorRecord, make_record_id

        doc = RetrievedDocument(
            id="rec-1",
            text="chunk body",
            score=0.95,
            metadata={"source": "a.txt"},
            chunk_id=10,
            document_id=2,
        )
        assert doc.id == "rec-1"
        assert doc.text == "chunk body"
        assert doc.score == pytest.approx(0.95)
        assert doc.metadata == {"source": "a.txt"}
        assert doc.chunk_id == 10
        assert doc.document_id == 2

        rid1 = make_record_id("project_1", 10)
        rid2 = make_record_id("project_1", 10)
        rid3 = make_record_id("project_2", 10)
        assert rid1 == rid2
        assert rid1 != rid3

        rec = VectorRecord(id=rid1, vector=[0.1, 0.2], text="hello")
        assert rec.metadata == {}
        assert rec.chunk_id is None


class TestEnums:
    def test_enum_values(self):
        from stores.vectordb.VectorDBEnum import PgVectorIndexType

        assert DataBaseEnum.PROJECT_COLLECTION.value == "projects"
        assert DocumentTypeEnum.PDF.value == "pdf"
        assert DocumentTypeEnum.TXT.value == "txt"
        assert ProcessingEnum.PDF.value == ".pdf"
        assert ProcessingEnum.TXT.value == ".txt"
        assert ResponseSignal.FILE_VALIDATED_SUCCESSFULLY.value == "FILE_VALIDATED_SUCCESSFULLY"
        assert LLMEnums.OPENAI.value == "OPENAI"
        assert LLMEnums.GEMINI.value == "GEMINI"
        assert OpenAIEnums.USER.value == "user"
        assert GeminiEnums.MODEL.value == "model"
        assert VectorDbEnums.QDRANT.value == "QDRANT"
        assert VectorDbEnums.PGVECTOR.value == "PGVECTOR"
        assert DistanceMethodEnums.COSINE.value == "cosine"
        assert DistanceMethodEnums.DOT.value == "dot"
        assert PgVectorIndexType.HNSW.value == "hnsw"
        assert PgVectorIndexType.IVFFLAT.value == "ivfflat"
