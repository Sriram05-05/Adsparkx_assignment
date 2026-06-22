import os

CHROMA_DB_DIR = os.getenv("CHROMA_DB_DIR", "./chroma_db")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-004")
GENERATOR_MODEL = os.getenv("GENERATOR_MODEL", "gemini-2.5-flash-preview-09-2025")
ESCALATION_THRESHOLD = float(os.getenv("ESCALATION_THRESHOLD", "0.4"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "400"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "40"))
TOP_K = int(os.getenv("TOP_K", "3"))
