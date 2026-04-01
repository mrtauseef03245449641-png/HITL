import os
from dataclasses import dataclass
from dotenv import load_dotenv


# Load environment variables from .env file
load_dotenv()

@dataclass
class Config:
    """Configuration settings for the RAG system"""
    # Ollama settings
    OLLAMA_HOST: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")

    # Legacy - kept for backwards compatibility
    OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "qwen3.5:cloud")

    # Multi-model agent configuration
    # Main coordinator model - handles overall workflow
    COORDINATOR_MODEL: str = os.getenv("COORDINATOR_MODEL", "qwen3.5:cloud")

    # Query handler model - processes user queries
    QUERY_MODEL: str = os.getenv("QUERY_MODEL", "minimax-m2.5:cloud")

    # HITL QA model - handles quality assurance and verification
    QA_MODEL: str = os.getenv("QA_MODEL", "qwen3.5:cloud")

    # Web search model - handles DuckDuckGo and Wikipedia searches
    SEARCH_MODEL: str = os.getenv("SEARCH_MODEL", "qwen3.5:cloud")

    # Embedding model settings
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"

    # Document processing settings
    CHUNK_SIZE: int = 800       # Size of text chunks for vector storage
    CHUNK_OVERLAP: int = 100     # Characters to overlap between chunks
    MAX_RESULTS: int = 5         # Maximum search results to return
    MAX_HISTORY: int = 2         # Number of conversation messages to remember

    # Database paths
    FAISS_PATH: str = "./faiss_db"  # Faiss storage location

    # PostgreSQL database settings
    DB_HOST: str = os.getenv("DB_HOST", "localhost")
    DB_PORT: int = int(os.getenv("DB_PORT", "5432"))
    DB_NAME: str = os.getenv("DB_NAME", "ragchatbot")
    DB_USER: str = os.getenv("DB_USER", "postgres")
    DB_PASSWORD: str = os.getenv("DB_PASSWORD", "postgres")
    USE_PGVECTOR: bool = os.getenv("USE_PGVECTOR", "true").lower() == "true"

config = Config()
