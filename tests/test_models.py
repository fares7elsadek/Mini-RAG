from datetime import UTC, datetime
from unittest.mock import MagicMock

import pytest

from models.DataChunkModel import DataChunkModel
from models.database.data_chunk import DataChunk
from models.database.document import Document
from models.database.project import Project
from models.DocumentModel import DocumentModel
from models.enums.DataBaseEnum import DocumentTypeEnum
from models.ProjectModel import ProjectModel
from models.schemas.schemas import DataChunkCreate, DocumentCreate, ProjectCreate


def _make_orm_project(pid: int = 1, name: str = "demo", is_indexed: bool = False) -> Project:
    now = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
    return Project(
        id=pid,
        project_name=name,
        is_indexed=is_indexed,
        created_at=now,
        updated_at=now,
    )


def _make_orm_document(did: int = 10, pid: int = 1, processed: bool = False) -> Document:
    now = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
    return Document(
        id=did,
        project_id=pid,
        document_name="file.txt",
        document_path="/tmp/file.txt",
        document_type=DocumentTypeEnum.TXT,
        document_size=50,
        uploaded_at=now,
        updated_at=now,
        is_processed_to_chunks=processed,
    )


def _make_orm_chunk(cid: int = 100, pid: int = 1, did: int = 10, order: int = 1) -> DataChunk:
    return DataChunk(
        id=cid,
        chunk_txt=f"chunk-{order}",
        chunk_metadata={"source": "file.txt"},
        chunk_order=order,
        chunk_project_id=pid,
        chunk_document_id=did,
    )


class TestProjectModel:
    @pytest.mark.anyio
    async def test_create_project(self, mock_db_session):
        now = datetime(2026, 1, 1, tzinfo=UTC)

        async def fake_refresh(obj):
            obj.id = 7
            obj.is_indexed = False
            obj.created_at = now
            obj.updated_at = now

        mock_db_session.refresh.side_effect = fake_refresh

        model = ProjectModel(db_client=mock_db_session)
        res = await model.create_project(ProjectCreate(project_name="alpha"))

        mock_db_session.add.assert_called_once()
        mock_db_session.flush.assert_awaited_once()
        mock_db_session.refresh.assert_awaited_once()
        assert res.id == 7
        assert res.project_name == "alpha"
        assert res.is_indexed is False

    @pytest.mark.anyio
    async def test_get_project_found_and_not_found(self, mock_db_session):
        model = ProjectModel(db_client=mock_db_session)

        found_result = MagicMock()
        found_result.scalar_one_or_none.return_value = _make_orm_project(pid=3, name="found")
        mock_db_session.execute.return_value = found_result

        res = await model.get_project(project_id=3)
        assert res is not None
        assert res.id == 3
        assert res.project_name == "found"

        empty_result = MagicMock()
        empty_result.scalar_one_or_none.return_value = None
        mock_db_session.execute.return_value = empty_result

        assert await model.get_project(project_id=999) is None

    @pytest.mark.anyio
    async def test_delete_project(self, mock_db_session):
        model = ProjectModel(db_client=mock_db_session)

        res_deleted = MagicMock(rowcount=1)
        mock_db_session.execute.return_value = res_deleted
        assert await model.delete_project(project_id=1) is True

        res_none = MagicMock(rowcount=0)
        mock_db_session.execute.return_value = res_none
        assert await model.delete_project(project_id=999) is False

    @pytest.mark.anyio
    async def test_get_all_projects_pagination_and_validation(self, mock_db_session):
        model = ProjectModel(db_client=mock_db_session)

        with pytest.raises(ValueError, match="greater than zero"):
            await model.get_all_projects(page=0, size=10)

        with pytest.raises(ValueError, match="greater than zero"):
            await model.get_all_projects(page=1, size=0)

        # Non-empty paginated result
        mock_db_session.scalar.return_value = 5
        exec_res = MagicMock()
        exec_res.scalars.return_value.all.return_value = [
            _make_orm_project(pid=1, name="p1"),
            _make_orm_project(pid=2, name="p2"),
        ]
        mock_db_session.execute.return_value = exec_res

        projects, total_pages = await model.get_all_projects(page=1, size=2)
        assert len(projects) == 2
        assert total_pages == 3

        # Empty DB
        mock_db_session.scalar.return_value = 0
        exec_res.scalars.return_value.all.return_value = []
        projects, total_pages = await model.get_all_projects(page=1, size=10)
        assert projects == []
        assert total_pages == 0

    @pytest.mark.anyio
    async def test_index_project(self, mock_db_session):
        model = ProjectModel(db_client=mock_db_session)

        mock_db_session.execute.return_value = MagicMock(rowcount=1)
        assert await model.index_project(project_id=1) is True

        mock_db_session.execute.return_value = MagicMock(rowcount=0)
        assert await model.index_project(project_id=99) is False


class TestDocumentModel:
    @pytest.mark.anyio
    async def test_create_document(self, mock_db_session):
        now = datetime(2026, 1, 1, tzinfo=UTC)

        async def fake_refresh(obj):
            obj.id = 12
            obj.uploaded_at = now
            obj.updated_at = now
            obj.is_processed_to_chunks = False

        mock_db_session.refresh.side_effect = fake_refresh

        model = DocumentModel(db_client=mock_db_session)
        payload = DocumentCreate(
            project_id=1,
            document_name="doc.pdf",
            document_path="/tmp/doc.pdf",
            document_type=DocumentTypeEnum.PDF,
            document_size=2048,
        )
        res = await model.create_document(payload)
        assert res.id == 12
        assert res.document_type == DocumentTypeEnum.PDF
        assert res.is_processed_to_chunks is False

    @pytest.mark.anyio
    async def test_get_document(self, mock_db_session):
        model = DocumentModel(db_client=mock_db_session)

        found = MagicMock()
        found.scalar_one_or_none.return_value = _make_orm_document(did=10)
        mock_db_session.execute.return_value = found
        assert (await model.get_document(10)).id == 10

        missing = MagicMock()
        missing.scalar_one_or_none.return_value = None
        mock_db_session.execute.return_value = missing
        assert await model.get_document(404) is None

    @pytest.mark.anyio
    async def test_process_and_delete_document(self, mock_db_session):
        model = DocumentModel(db_client=mock_db_session)

        mock_db_session.execute.return_value = MagicMock(rowcount=1)
        assert await model.process_document(10) is True
        assert await model.delete_document(10) is True

        mock_db_session.execute.return_value = MagicMock(rowcount=0)
        assert await model.process_document(10) is False
        assert await model.delete_document(10) is False

    @pytest.mark.anyio
    async def test_get_documents_by_project_and_delete_by_project(self, mock_db_session):
        model = DocumentModel(db_client=mock_db_session)

        exec_res = MagicMock()
        exec_res.scalars.return_value.all.return_value = [
            _make_orm_document(did=1, pid=5),
            _make_orm_document(did=2, pid=5),
        ]
        mock_db_session.execute.return_value = exec_res

        docs = await model.get_documents_by_project(project_id=5)
        assert [d.id for d in docs] == [1, 2]

        mock_db_session.execute.return_value = MagicMock(rowcount=2)
        deleted_count = await model.delete_documents_by_project(project_id=5)
        assert deleted_count == 2
        assert isinstance(deleted_count, int)

        mock_db_session.execute.return_value = MagicMock(rowcount=None)
        assert await model.delete_documents_by_project(project_id=5) == 0

    @pytest.mark.anyio
    async def test_get_all_documents_pagination_and_validation(self, mock_db_session):
        model = DocumentModel(db_client=mock_db_session)

        with pytest.raises(ValueError, match="greater than zero"):
            await model.get_all_documents(page=0, size=5)

        mock_db_session.scalar.return_value = 3
        exec_res = MagicMock()
        exec_res.scalars.return_value.all.return_value = [_make_orm_document(did=1)]
        mock_db_session.execute.return_value = exec_res

        docs, pages = await model.get_all_documents(page=1, size=2)
        assert len(docs) == 1
        assert pages == 2


class TestDataChunkModel:
    @pytest.mark.anyio
    async def test_create_and_get_single_chunk(self, mock_db_session):
        async def fake_refresh(obj):
            obj.id = 55

        mock_db_session.refresh.side_effect = fake_refresh

        model = DataChunkModel(db_client=mock_db_session)
        created = await model.create_single_chunk(
            DataChunkCreate(
                chunk_txt="hello",
                chunk_metadata={"k": "v"},
                chunk_order=1,
                chunk_project_id=1,
                chunk_document_id=10,
            )
        )
        assert created.id == 55
        assert created.chunk_txt == "hello"

        found = MagicMock()
        found.scalar_one_or_none.return_value = _make_orm_chunk(cid=55)
        mock_db_session.execute.return_value = found
        assert (await model.get_chunk(55)).id == 55

        missing = MagicMock()
        missing.scalar_one_or_none.return_value = None
        mock_db_session.execute.return_value = missing
        assert await model.get_chunk(999) is None

    @pytest.mark.anyio
    async def test_insert_many_chunks_batching_and_validation(self, mock_db_session):
        model = DataChunkModel(db_client=mock_db_session)

        with pytest.raises(ValueError, match="batch_size"):
            await model.insert_many_chunks(chunks=[], batch_size=0)

        assert await model.insert_many_chunks(chunks=[]) == 0
        mock_db_session.add_all.assert_not_called()

        chunks = [
            DataChunkCreate(
                chunk_txt=f"chunk {i}",
                chunk_order=i,
                chunk_project_id=1,
                chunk_document_id=10,
            )
            for i in range(5)
        ]
        count = await model.insert_many_chunks(chunks=chunks, batch_size=2)
        assert count == 5
        assert mock_db_session.add_all.call_count == 3  # batches of 2, 2, 1
        assert mock_db_session.flush.await_count == 3

    @pytest.mark.anyio
    async def test_get_and_delete_chunks(self, mock_db_session):
        model = DataChunkModel(db_client=mock_db_session)

        exec_res = MagicMock()
        exec_res.scalars.return_value.all.return_value = [
            _make_orm_chunk(cid=1, order=1),
            _make_orm_chunk(cid=2, order=2),
        ]
        mock_db_session.execute.return_value = exec_res

        chunks = await model.get_chunks_by_document_id(document_id=10)
        assert [c.chunk_order for c in chunks] == [1, 2]

        mock_db_session.execute.return_value = MagicMock(rowcount=4)
        assert await model.delete_chunks_by_document_id(document_id=10) == 4

        mock_db_session.execute.return_value = MagicMock(rowcount=None)
        assert await model.delete_chunks_by_project_id(project_id=1) == 0
