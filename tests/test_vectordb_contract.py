"""Cross-provider contract test suite for VectorDbInterface.

Every backend (QDrantDbProvider, PGVectorDbProvider, and any future provider)
must pass the exact same behavioral contract.
"""

import os

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from stores.vectordb.dtos.RetrievedDocument import RetrievedDocument
from stores.vectordb.dtos.VectorRecord import VectorRecord, make_record_id
from stores.vectordb.exceptions import VectorStoreError
from stores.vectordb.providers.PGVectorDb import PGVectorDbProvider
from stores.vectordb.providers.QDrantDb import QDrantDbProvider
from stores.vectordb.VectorDBEnum import DistanceMethodEnums, PgVectorIndexType
from stores.vectordb.VectorDbInterface import VectorDbInterface


async def _run_vector_store_contract(store: VectorDbInterface, namespace: str) -> None:
    """Shared contract assertions executed against any VectorDbInterface provider."""
    assert await store.health_check() is True

    await store.ensure_namespace(namespace, dimension=4)

    r1_id = make_record_id(namespace, 1)
    r2_id = make_record_id(namespace, 2)
    r3_id = make_record_id(namespace, 3)

    records = [
        VectorRecord(
            id=r1_id,
            vector=[1.0, 0.0, 0.0, 0.0],
            text="FastAPI is a modern Python web framework.",
            metadata={"source": "doc1.txt", "topic": "web"},
            chunk_id=1,
            document_id=10,
        ),
        VectorRecord(
            id=r2_id,
            vector=[0.0, 1.0, 0.0, 0.0],
            text="PostgreSQL with pgvector stores embeddings.",
            metadata={"source": "doc2.txt", "topic": "db"},
            chunk_id=2,
            document_id=20,
        ),
        VectorRecord(
            id=r3_id,
            vector=[0.7, 0.7, 0.0, 0.0],
            text="Uvicorn runs ASGI applications.",
            metadata={"source": "doc1.txt", "topic": "web"},
            chunk_id=3,
            document_id=10,
        ),
    ]

    # 1. Upsert & namespace_exists
    count = await store.upsert(namespace, records, batch_size=2)
    assert count == 3
    assert await store.namespace_exists(namespace) is True

    # 2. Basic vector search ordering & DTO fields
    hits = await store.search(namespace, query_vector=[1.0, 0.0, 0.0, 0.0], top_k=2)
    assert len(hits) == 2
    assert all(isinstance(h, RetrievedDocument) for h in hits)
    assert hits[0].id == r1_id
    assert hits[0].text == "FastAPI is a modern Python web framework."
    assert hits[0].metadata == {"source": "doc1.txt", "topic": "web"}
    assert hits[0].chunk_id == 1
    assert hits[0].document_id == 10
    assert hits[0].score >= hits[1].score

    # 3. Idempotent re-upsert updates text without duplicating records
    updated_r1 = records[0].model_copy(update={"text": "FastAPI is super fast."})
    await store.upsert(namespace, [updated_r1])
    hits_after_update = await store.search(namespace, query_vector=[1.0, 0.0, 0.0, 0.0], top_k=10)
    assert len(hits_after_update) == 3
    assert hits_after_update[0].text == "FastAPI is super fast."

    # 4. Metadata filtering
    db_hits = await store.search(
        namespace,
        query_vector=[1.0, 0.0, 0.0, 0.0],
        top_k=5,
        metadata_filter={"topic": "db"},
    )
    assert len(db_hits) == 1
    assert db_hits[0].id == r2_id

    # 5. Score threshold
    strict_hits = await store.search(
        namespace,
        query_vector=[1.0, 0.0, 0.0, 0.0],
        top_k=5,
        score_threshold=0.95,
    )
    assert len(strict_hits) == 1
    assert strict_hits[0].id == r1_id

    # 6. Delete by id
    deleted_by_id = await store.delete(namespace, ids=[r3_id])
    assert deleted_by_id == 1
    remaining = await store.search(namespace, query_vector=[1.0, 0.0, 0.0, 0.0], top_k=10)
    assert {h.id for h in remaining} == {r1_id, r2_id}

    # 7. Delete by metadata filter
    deleted_by_meta = await store.delete(namespace, metadata_filter={"topic": "db"})
    assert deleted_by_meta == 1
    remaining2 = await store.search(namespace, query_vector=[1.0, 0.0, 0.0, 0.0], top_k=10)
    assert {h.id for h in remaining2} == {r1_id}

    # 8. Guard errors
    with pytest.raises(VectorStoreError):
        await store.delete(namespace)

    # 9. Delete namespace cleans up everything
    deleted_ns = await store.delete_namespace(namespace)
    assert deleted_ns == 1
    assert await store.namespace_exists(namespace) is False


@pytest.mark.anyio
async def test_qdrant_in_memory_contract():
    store = QDrantDbProvider(db_path=":memory:", distance_method=DistanceMethodEnums.COSINE)
    await store.connect()
    try:
        await _run_vector_store_contract(store, namespace="contract_qdrant")
    finally:
        await store.disconnect()


@pytest.mark.integration
@pytest.mark.anyio
async def test_pgvector_integration_contract():
    pg_url = os.environ.get("TEST_PG_URL")
    if not pg_url:
        pytest.skip("Set TEST_PG_URL to run pgvector integration tests.")

    engine = create_async_engine(pg_url)
    table = "vector_embeddings_contract_test"
    try:
        async with engine.begin() as conn:
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            await conn.execute(text(f"DROP TABLE IF EXISTS {table}"))
            await conn.execute(
                text(
                    f"""
                    CREATE TABLE {table} (
                        id UUID PRIMARY KEY,
                        namespace VARCHAR(128) NOT NULL,
                        chunk_id INTEGER NULL,
                        document_id INTEGER NULL,
                        text TEXT NOT NULL,
                        metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                        embedding vector(4) NOT NULL,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT now()
                    )
                    """
                )
            )

        store = PGVectorDbProvider(
            engine=engine,
            distance_method=DistanceMethodEnums.COSINE,
            index_type=PgVectorIndexType.HNSW,
            table_name=table,
        )
        await store.connect()
        try:
            await _run_vector_store_contract(store, namespace="contract_pg")
        finally:
            await store.disconnect()
    finally:
        async with engine.begin() as conn:
            await conn.execute(text(f"DROP TABLE IF EXISTS {table}"))
        await engine.dispose()
