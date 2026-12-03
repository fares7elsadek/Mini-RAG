from enum import Enum

class VectorDbEnums(Enum):
    QDRANT = "QDRANT"
    PGVECTOR = "PGVECTOR"


class DistanceMethodEnums(Enum):
    COSINE = "cosine"
    DOT = "dot"


class PgVectorIndexType(Enum):
    HNSW = "hnsw"
    IVFFlat = "ivfflat"

class PgVectorDistanceMethod(Enum):
    COSINE = "vector_cosine_ops"