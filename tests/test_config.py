"""
Tests for configuration management.
"""

import pytest
import os
from src.config import Config, get_config


def test_config_from_env(monkeypatch):
    """Test loading config from environment variables."""
    monkeypatch.setenv("CHUNK_SIZE", "1000")
    monkeypatch.setenv("CHUNK_OVERLAP", "250")
    monkeypatch.setenv("EMBEDDING_MODEL", "test-model")

    config = Config.from_env()

    assert config.chunk_size == 1000
    assert config.chunk_overlap == 250
    assert config.embedding_model == "test-model"


def test_config_defaults(monkeypatch):
    """Test default values when env vars not set."""
    # Mock load_dotenv to prevent loading from .env file
    monkeypatch.setattr("src.config.load_dotenv", lambda: None)

    # Clear relevant env vars
    for key in ["CHUNK_SIZE", "CHUNK_OVERLAP", "OLLAMA_BASE_URL", "EMBEDDING_MODEL", "LLM_MODEL", "CHROMA_DB_PATH", "DATASET_PATH"]:
        monkeypatch.delenv(key, raising=False)

    config = Config.from_env()

    assert config.chunk_size == 800
    assert config.chunk_overlap == 200
    assert config.ollama_base_url == "http://localhost:11434"
    assert config.embedding_model == "nomic-embed-text"
    assert config.llm_model == "llama3.2"


def test_config_validation_negative_chunk_size():
    """Test that negative chunk_size raises ValueError."""
    with pytest.raises(ValueError, match="chunk_size must be positive"):
        Config(
            ollama_base_url="http://localhost:11434",
            embedding_model="test",
            llm_model="test",
            chunk_size=-100,
            chunk_overlap=20,
            chroma_db_path="./test",
            dataset_path="./test"
        )


def test_config_validation_zero_chunk_size():
    """Test that zero chunk_size raises ValueError."""
    with pytest.raises(ValueError, match="chunk_size must be positive"):
        Config(
            ollama_base_url="http://localhost:11434",
            embedding_model="test",
            llm_model="test",
            chunk_size=0,
            chunk_overlap=20,
            chroma_db_path="./test",
            dataset_path="./test"
        )


def test_config_validation_negative_overlap():
    """Test that negative chunk_overlap raises ValueError."""
    with pytest.raises(ValueError, match="chunk_overlap must be non-negative"):
        Config(
            ollama_base_url="http://localhost:11434",
            embedding_model="test",
            llm_model="test",
            chunk_size=100,
            chunk_overlap=-10,
            chroma_db_path="./test",
            dataset_path="./test"
        )


def test_config_validation_overlap_too_large():
    """Test that chunk_overlap >= chunk_size raises ValueError."""
    with pytest.raises(ValueError, match="chunk_overlap.*must be less than chunk_size"):
        Config(
            ollama_base_url="http://localhost:11434",
            embedding_model="test",
            llm_model="test",
            chunk_size=100,
            chunk_overlap=100,
            chroma_db_path="./test",
            dataset_path="./test"
        )


def test_config_validation_overlap_greater_than_size():
    """Test that chunk_overlap > chunk_size raises ValueError."""
    with pytest.raises(ValueError, match="chunk_overlap.*must be less than chunk_size"):
        Config(
            ollama_base_url="http://localhost:11434",
            embedding_model="test",
            llm_model="test",
            chunk_size=100,
            chunk_overlap=150,
            chroma_db_path="./test",
            dataset_path="./test"
        )


def test_config_display():
    """Test config display method."""
    config = Config(
        ollama_base_url="http://localhost:11434",
        embedding_model="nomic-embed-text",
        llm_model="llama3.2",
        chunk_size=100,
        chunk_overlap=20,
        chroma_db_path="./chroma_db",
        dataset_path="./data/test"
    )

    display = config.display()

    assert "RAG Configuration" in display
    assert "100" in display  # chunk_size
    assert "20" in display  # chunk_overlap
    assert "nomic-embed-text" in display
    assert "llama3.2" in display
    assert "http://localhost:11434" in display


def test_get_config(monkeypatch):
    """Test convenience function get_config()."""
    monkeypatch.setenv("CHUNK_SIZE", "500")

    config = get_config()

    assert isinstance(config, Config)
    assert config.chunk_size == 500
