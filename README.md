# Mini-RAG

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.142%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![PostgreSQL + pgvector](https://img.shields.io/badge/PostgreSQL-pgvector-336791.svg)](https://github.com/pgvector/pgvector)
[![Qdrant](https://img.shields.io/badge/VectorDB-Qdrant-dc244c.svg)](https://qdrant.tech/)
[![uv](https://img.shields.io/badge/package%20manager-uv-DE5FE9.svg)](https://docs.astral.sh/uv/)

A modular, asynchronous **Retrieval-Augmented Generation (RAG)** backend built with **FastAPI**, **SQLAlchemy (async)**, **PostgreSQL + pgvector**, and **Qdrant**. Mini-RAG provides a complete document-to-answer pipeline with project-level isolation, pluggable LLM and vector store backends, and grounded question answering.

---

## Table of Contents

- [Features](#features)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Tech Stack](#tech-stack)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
  - [Configuration](#configuration)
  - [Database Setup & Migrations](#database-setup--migrations)
  - [Running the Application](#running-the-application)
- [API Reference](#api-reference)
- [End-to-End Usage Example](#end-to-end-usage-example)
- [Testing](#testing)

---

## Features

- **Project-Scoped Multi-Tenancy**: Organize documents, chunks, and vector namespaces (`project_<id>`) per project, with cascading cleanup across PostgreSQL, the vector store, and local storage.
- **Document Ingestion & Chunking**: Async file uploads for `.pdf` (via PyMuPDF) and `.txt` files with MIME/extension/size validation and configurable recursive character text splitting (`chunk_size`, `overlap_size`).
- **Pluggable LLM & Embedding Providers**: Factory-based abstraction supporting **OpenAI** (including custom OpenAI-compatible base URLs) and **Google Gemini**, allowing independent selection of generation and embedding backends.
- **Pluggable Vector Databases**: Swap seamlessly between **PostgreSQL (`pgvector`)** (supporting `hnsw` and `ivfflat` indexes) and **Qdrant** (local disk or remote URL) with `COSINE` or `DOT` distance metrics.
- **Grounded RAG Prompting**: Retrieves top-$k$ relevant chunks and instructs the LLM to answer strictly from the retrieved context without hallucinating external facts.
- **Async-First & Production-Minded**: Built on `asyncpg`, `aiofiles`, FastAPI lifespan management, Alembic async migrations, structured logging, centralized exception handling, and a unit/integration `pytest` suite.

---

## Architecture

```mermaid
flowchart LR
    Client["Client / API Consumer"] --> API["FastAPI Routes (/api/v1)"]

    subgraph Core["Application Layer"]
        API --> PC["ProjectController"]
        API --> DC["DataController & ProcessController"]
        API --> NC["NLPController"]
    end

    subgraph Storage["Persistence & Providers"]
        PG[("PostgreSQL (SQLAlchemy Async)")]
        FS[("Local File Storage")]
        VDB[("Vector Store (pgvector / Qdrant)")]
        LLM["LLM & Embeddings (OpenAI / Gemini)"]
    end

    PC --> PG
    DC --> FS
    DC --> PG
    NC --> PG
    NC --> VDB
    NC --> LLM
```

### RAG Pipeline Flow

1. **Create Project** — Registers a project workspace and namespace (`project_<id>`).
2. **Upload Document** — Validates and streams `.pdf` or `.txt` files to disk and records metadata in PostgreSQL.
3. **Process Document** — Extracts text (with page metadata for PDFs), splits it into overlapping chunks, and persists chunks atomically.
4. **Index Project** — Generates embeddings for all processed document chunks and upserts them into the configured vector store.
5. **Search / Prompt** — Embeds incoming queries, retrieves the most relevant chunks, and either returns them directly (`/search`) or synthesizes a grounded answer via the generation LLM (`/prompt`).

---

## Project Structure

```text
Mini-RAG/
├── alembic/                        # Async Alembic database migrations
│   ├── env.py
│   └── versions/
├── docker/
│   └── docker-compose.yaml         # PostgreSQL 17 + pgvector container
├── src/
│   ├── app.py                      # FastAPI entrypoint, lifespan, middleware & routers
│   ├── controllers/                # Business logic (Project, Data, Process, NLP)
│   ├── core/                       # DI dependencies, custom exceptions, logging
│   ├── helper/
│   │   └── config.py               # Pydantic Settings configuration loader
│   ├── models/
│   │   ├── database/               # SQLAlchemy ORM models (Project, Document, DataChunk, VectorEmbedding)
│   │   ├── enums/                  # Response signals & DB/processing enums
│   │   └── schemas/                # Pydantic request/response schemas
│   ├── routes/                     # FastAPI routers (base, project, data, document, nlp)
│   └── stores/
│       ├── llm/                    # LLMInterface, LLMFactory, OpenAI & Gemini providers
│       └── vectordb/               # VectorDbInterface, VectorDbFactory, pgvector & Qdrant providers
├── tests/                          # Unit & integration test suite
├── .env.example                    # Environment variable template
├── alembic.ini                     # Alembic configuration
└── pyproject.toml                  # Project metadata, dependencies & pytest config
```

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Web Framework** | FastAPI, Uvicorn, Pydantic v2 |
| **Relational Database** | PostgreSQL 17, SQLAlchemy 2 (Async), `asyncpg`, Alembic |
| **Vector Database** | `pgvector` (HNSW / IVFFlat) or Qdrant (`qdrant-client`) |
| **LLM & Embeddings** | OpenAI SDK (`openai`), Google GenAI SDK (`google-genai`) |
| **Document Processing** | PyMuPDF (`pymupdf`), `langchain-text-splitters`, `aiofiles` |
| **Testing & Tooling** | `pytest`, `uv`, Docker Compose |

---

## Getting Started

### Prerequisites

- **Python 3.12+**
- **[uv](https://docs.astral.sh/uv/)** (recommended) or `pip`
- **Docker & Docker Compose** (for running PostgreSQL with `pgvector`)
- An API key for **OpenAI** and/or **Google Gemini**

### Installation

```bash
git clone <your-repo-url>
cd Mini-RAG
uv sync
```

### Configuration

Copy the example environment file and fill in your credentials and model settings:

```bash
cp .env.example .env
```

#### Key Environment Variables

| Variable | Description | Example |
| :--- | :--- | :--- |
| `APP_NAME` / `APP_VERSION` | Application metadata | `MINI-RAG` / `1.0` |
| `SQLALCHEMY_DATABASE_CONNECTION` | Async PostgreSQL connection string | `postgresql+asyncpg://admin:password@localhost:5432/mini_rag` |
| `FILE_ALLOWED_TYPES` | Allowed MIME types | `["text/plain","application/pdf"]` |
| `FILE_ALLOWED_EXTENSIONS` | Allowed file extensions | `["txt","pdf"]` |
| `FILE_MAX_SIZE_IN_MB` | Maximum upload file size (MB) | `10` |
| `GENERATION_BACKEND` | LLM provider for answer generation (`OPENAI` or `GEMINI`) | `OPENAI` |
| `EMBEDDING_BACKEND` | LLM provider for embeddings (`OPENAI` or `GEMINI`) | `OPENAI` |
| `OPENAI_KEY` / `OPENAI_URL` | OpenAI API key and optional custom base URL | `sk-...` |
| `GEMINI_API_KEY` | Google Gemini API key | `AIza...` |
| `GENERATION_MODEL_ID` | Model ID for text generation | `gpt-4o-mini` / `gemini-2.5-flash` |
| `EMBEDDING_MODEL_ID` | Model ID for embeddings | `text-embedding-3-small` |
| `EMBEDDING_MODEL_SIZE` | Embedding vector dimensionality | `1536` |
| `VEC_DB_BACKEND` | Vector store backend (`PGVECTOR` or `QDRANT`) | `PGVECTOR` |
| `VEC_DB_DISTANCE_METHOD` | Similarity metric (`COSINE` or `DOT`) | `COSINE` |
| `PGVECTOR_INDEX_TYPE` | pgvector index type (`hnsw` or `ivfflat`) | `hnsw` |
| `VEC_DB_PATH` / `VEC_DB_URL` | Local storage folder or remote URL (for `QDRANT`) | `qdrant_db` |

### Database Setup & Migrations

Start PostgreSQL with `pgvector` using Docker Compose:

```bash
docker compose -f docker/docker-compose.yaml up -d
```

Apply the Alembic migrations (reads `SQLALCHEMY_DATABASE_CONNECTION` automatically from `.env`):

```bash
uv run alembic upgrade head
```

### Running the Application

Start the FastAPI development server:

```bash
uv run uvicorn app:app --app-dir src --reload --host 0.0.0.0 --port 8000
```

Once running, access:
- **Interactive API Docs (Swagger UI)**: `http://localhost:8000/docs`
- **ReDoc**: `http://localhost:8000/redoc`
- **Liveness Probe**: `http://localhost:8000/health`

---

## API Reference

### Health & Metadata

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Lightweight liveness probe |
| `GET` | `/api/v1/info` | Application name, version, allowed file types, and max upload size |

### Projects

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/api/v1/project` | Create a new project (`{"project_name": "..."}`) |
| `GET` | `/api/v1/project?project_id={id}` | Retrieve a project by ID |
| `GET` | `/api/v1/project/all?page=1&size=10` | Paginated list of projects |
| `DELETE` | `/api/v1/project?project_id={id}` | Delete project, documents, chunks, vector namespace, and files |

### Data Ingestion & Processing

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/api/v1/data/upload/{project_id}` | Upload a `.pdf` or `.txt` file (`multipart/form-data`) |
| `POST` | `/api/v1/data/process/{project_id}` | Split an uploaded document into chunks (`file_id`, `chunk_size`, `overlap_size`) |

### Documents

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/v1/document?document_id={id}` | Retrieve a document by ID |
| `GET` | `/api/v1/document/all?page=1&size=10` | Paginated list of all documents |
| `GET` | `/api/v1/document/project/{project_id}` | List all documents belonging to a project |
| `DELETE` | `/api/v1/document?document_id={id}` | Delete a document, its chunks, and its file on disk |

### NLP (Indexing, Search & RAG)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/api/v1/nlp/index/{project_id}` | Embed and index all processed chunks for a project |
| `POST` | `/api/v1/nlp/search/{project_id}` | Semantic vector search (`{"text": "...", "limit": 5}`) |
| `POST` | `/api/v1/nlp/prompt/{project_id}` | Ask a question and receive a context-grounded LLM answer (`{"prompt": "..."}`) |

---

## End-to-End Usage Example

```bash
# 1. Create a project
curl -X POST http://localhost:8000/api/v1/project \
  -H "Content-Type: application/json" \
  -d '{"project_name": "company-handbook"}'

# 2. Upload a document (replace project_id=1 as needed)
curl -X POST http://localhost:8000/api/v1/data/upload/1 \
  -F "file=@./handbook.pdf"

# 3. Chunk the uploaded document (replace file_id=1 with the returned document id)
curl -X POST http://localhost:8000/api/v1/data/process/1 \
  -H "Content-Type: application/json" \
  -d '{"file_id": 1, "chunk_size": 500, "overlap_size": 50}'

# 4. Embed and index the project into the vector store
curl -X POST http://localhost:8000/api/v1/nlp/index/1

# 5. Perform semantic search
curl -X POST http://localhost:8000/api/v1/nlp/search/1 \
  -H "Content-Type: application/json" \
  -d '{"text": "What is the remote work policy?", "limit": 5}'

# 6. Ask a RAG question
curl -X POST http://localhost:8000/api/v1/nlp/prompt/1 \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Summarize the remote work policy."}'
```

---

## Testing

Unit tests run by default (integration tests requiring external services are excluded via `pyproject.toml`):

```bash
uv run pytest
```

To run integration tests (requires a running PostgreSQL + `pgvector` instance):

```bash
uv run pytest -m integration
```
