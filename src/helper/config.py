
from pathlib import Path
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str
    APP_VERSION: str

    FILE_ALLOWED_TYPES: list[str]
    FILE_MAX_SIZE_IN_MB: int
    FILE_ALLOWED_EXTENSIONS: list[str]
    FILE_DEFAULT_CHUNK_SIZE: int

    MONGODB_CONNECTION_STRING: str
    MONGODB_DATABASE_NAME: str
    GENERATION_BACKEND_LITERAL: list[str] = None
    GENERATION_BACKEND: str
    EMBEDDING_BACKEND_LITERAL: list[str] = None
    EMBEDDING_BACKEND: str

    OPENAI_KEY: str | None = None
    OPENAI_URL: str | None = None

    GENERATION_MODEL_ID: str | None = None
    EMBEDDING_MODEL_ID: str | None = None
    EMBEDDING_MODEL_SIZE: int | None = None

    INPUT_DEFAULT_MAX_TOKENS: int | None = None
    GENERATE_DEFAULT_MAX_TOKENS: int | None = None
    GENERATE_DEFAULT_TEMPERATURE: float | None = None

    VEC_DB_PATH: str
    VEC_DB_DISTANCE_METHOD_LITERAL: list[str] = None
    VEC_DB_DISTANCE_METHOD: str
    VEC_DB_BACKEND_LITERAL: list[str] = None
    VEC_DB_BACKEND: str

    GEMINI_API_KEY: str

    SQLALCHEMY_DATABASE_CONNECTION: str


    PGVECTOR_INDEX_TYPE_LITERAL: list[str] = None
    PGVECTOR_INDEX_TYPE: str

    PGVECTOR_DISTANCE_METHOD_LITERAL: list[str] = None
    PGVECTOR_DISTANCE_METHOD: str


@lru_cache()
def get_settings() -> Settings:
    return Settings()
