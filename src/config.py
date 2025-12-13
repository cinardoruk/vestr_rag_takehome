"""
Configuration management for RAG system.
Loads environment variables and provides typed configuration.
"""

from dataclasses import dataclass
from typing import Optional
import os
from dotenv import load_dotenv


@dataclass
class Config:
    """
    Centralized configuration for the RAG system.

    All settings loaded from .env file with sensible defaults.
    Validates configuration on initialization.
    """

    # Ollama settings
    ollama_base_url: str
    embedding_model: str
    llm_model: str

    # Chunking settings
    chunk_size: int
    chunk_overlap: int

    # Database settings
    chroma_db_path: str

    # Data settings
    dataset_path: str

    def __post_init__(self):
        """Validate configuration values."""
        if self.chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {self.chunk_size}")
        if self.chunk_overlap < 0:
            raise ValueError(
                f"chunk_overlap must be non-negative, got {self.chunk_overlap}"
            )
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be less than "
                f"chunk_size ({self.chunk_size})"
            )

    @classmethod
    def from_env(cls) -> "Config":
        """
        Load configuration from .env file.

        Returns:
            Config instance with values from environment

        Raises:
            ValueError: If configuration validation fails
        """
        load_dotenv()

        return cls(
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            embedding_model=os.getenv("EMBEDDING_MODEL", "nomic-embed-text"),
            llm_model=os.getenv("LLM_MODEL", "llama3.2"),
            chunk_size=int(os.getenv("CHUNK_SIZE", "800")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "200")),
            chroma_db_path=os.getenv("CHROMA_DB_PATH", "./chroma_db"),
            dataset_path=os.getenv("DATASET_PATH", "./data/cnn_dailymail"),
        )

    def display(self) -> str:
        """Return formatted configuration for logging."""
        return f"""
RAG Configuration:
  Ollama URL: {self.ollama_base_url}
  Embedding Model: {self.embedding_model}
  LLM Model: {self.llm_model}
  Chunk Size: {self.chunk_size}
  Chunk Overlap: {self.chunk_overlap}
  ChromaDB Path: {self.chroma_db_path}
  Dataset Path: {self.dataset_path}
"""


def get_config() -> Config:
    """
    Convenience function to get configuration.

    Returns:
        Config instance loaded from environment
    """
    return Config.from_env()
