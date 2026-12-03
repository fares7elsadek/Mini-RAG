from typing import Any

from models import DataChunkModel
from models.database.data_chunk import DataChunk
from models.database.document import Document
from stores.llm.LLMInterface import LLMInterface
from stores.vectordb.dtos.RetrievedDocument import RetrievedDocument
from stores.vectordb.dtos.VectorRecord import VectorRecord, make_record_id
from stores.vectordb.VectorDbInterface import VectorDbInterface

from .BaseController import BaseController


class NLPController(BaseController):

    def __init__(
        self,
        vector_db_client: VectorDbInterface,
        llm_embedding_model_client: LLMInterface,
        llm_generation_model_client: LLMInterface,
        data_chunk_model: DataChunkModel,
        project_id: int,
    ):
        self.vector_db_client = vector_db_client
        self.llm_embedding_model_client = llm_embedding_model_client
        self.data_chunk_model = data_chunk_model
        self.project_id = project_id
        self.llm_generation_model_client = llm_generation_model_client
        self.RAG_PROMPT = """
            You are an AI assistant that answers questions based on the provided context.

            Your task is to answer the user's question using ONLY the information
            available in the provided context.

            ### Instructions:
            1. Carefully read all provided context chunks.
            2. Answer the question using relevant information from the context.
            3. Do not use external knowledge or make assumptions.
            4. If the context does not contain enough information to answer,
            explicitly say that you don't have enough information.
            5. If multiple context chunks contain relevant information, combine
            them into a clear and coherent answer.
            6. Do not invent facts, numbers, names, or details.
            7. Keep your answer clear, accurate, and concise.

            ### Context:
            {context}

            ### User Question:
            {question}

            ### Answer:
        """

    def get_namespace(self) -> str:
        return f"project_{self.project_id}".strip()

    async def ensure_namespace(self) -> None:
        await self.vector_db_client.ensure_namespace(
            namespace=self.get_namespace(),
            dimension=self.llm_embedding_model_client.embedding_size,
        )

    async def index_project_documents(self, documents: list[Document]):
        namespace = self.get_namespace()

        chunks: list[DataChunk] = []
        for doc in documents:
            result = await self.data_chunk_model.get_chunks_by_document_id(document_id=doc.id)
            chunks.extend(result)

        if len(chunks) == 0:
            return False, 0, 0

        records: list[VectorRecord] = []
        for chunk in chunks:
            vector = self.llm_embedding_model_client.embed_txt(txt=chunk.chunk_txt)
            records.append(
                VectorRecord(
                    id=make_record_id(namespace, chunk.id),
                    vector=vector,
                    text=chunk.chunk_txt,
                    metadata=chunk.chunk_metadata or {},
                    chunk_id=chunk.id,
                    document_id=chunk.chunk_document_id,
                )
            )

        await self.vector_db_client.upsert(namespace=namespace, records=records)
        return True, len(documents), len(chunks)

    async def search_in_vectordb(
        self,
        txt: str,
        limit: int,
        metadata_filter: dict[str, Any] | None = None,
        score_threshold: float | None = None,
    ) -> list[RetrievedDocument]:
        await self.ensure_namespace()
        namespace = self.get_namespace()

        vector = self.llm_embedding_model_client.embed_txt(txt=txt)
        if not vector:
            return []

        return await self.vector_db_client.search(
            namespace=namespace,
            query_vector=vector,
            top_k=limit,
            metadata_filter=metadata_filter,
            score_threshold=score_threshold,
        )

    def build_rag_prompt(
        self,
        chunks: list[str],
        question: str,
    ) -> str | None:
        if not chunks:
            return None

        context = "\n\n".join(
            f"[Chunk {index + 1}]\n{chunk}"
            for index, chunk in enumerate(chunks)
        )

        return self.RAG_PROMPT.format(
            context=context,
            question=question,
        )

    async def get_llm_answer(self, user_prompt: str) -> str | None:
        retrieved_documents = await self.search_in_vectordb(
            txt=user_prompt,
            limit=5,
        )

        if not retrieved_documents:
            return None

        chunks = [doc.text for doc in retrieved_documents]

        final_prompt = self.build_rag_prompt(
            chunks=chunks,
            question=user_prompt,
        )

        if final_prompt is None:
            return None

        return self.llm_generation_model_client.generate_txt(prompt=final_prompt)
