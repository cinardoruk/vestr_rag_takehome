"""
Shared test fixtures for the RAG project.

This module provides common fixtures and mocks used across all tests.
"""

import pytest
from pathlib import Path
from typing import List
from datasets import Dataset
from unittest.mock import Mock, MagicMock
from src.config import Config
from src.chunking import ChunkingConfig


@pytest.fixture
def test_config():
    """Provide a test configuration."""
    return Config(
        dataset_path="./data/cnn_dailymail",
        chroma_db_path="./test_chroma_db",
        chunk_size=800,
        chunk_overlap=200,
        embedding_model="nomic-embed-text",
        ollama_base_url="http://localhost:11434",
    )


@pytest.fixture
def chunking_config():
    """Provide a test chunking configuration."""
    return ChunkingConfig(
        chunk_size=100,
        chunk_overlap=20,
    )


@pytest.fixture
def sample_article():
    """Provide a sample article for testing."""
    return {
        "article": "This is a sample article. It has multiple sentences. "
        "This allows us to test chunking behavior. "
        "We can see how the text splitter works.",
        "id": "test-article-1",
        "highlights": "Sample article for testing",
    }


@pytest.fixture
def sample_articles():
    """Provide multiple sample articles for testing."""
    return [
        {
            "article": "First article content. " * 20,
            "id": "article-1",
            "highlights": "First highlights",
        },
        {
            "article": "Second article content. " * 20,
            "id": "article-2",
            "highlights": "Second highlights",
        },
        {
            "article": "Third article content. " * 20,
            "id": "article-3",
            "highlights": "Third highlights",
        },
    ]


@pytest.fixture
def sample_dataset(sample_articles):
    """Provide a sample dataset for testing."""
    data = {
        "article": [a["article"] for a in sample_articles],
        "id": [a["id"] for a in sample_articles],
        "highlights": [a["highlights"] for a in sample_articles],
    }
    return Dataset.from_dict(data)


@pytest.fixture
def sample_chunks():
    """Provide sample chunks for testing."""
    return [
        {
            "text": "First chunk of text",
            "metadata": {
                "source": "article-1",
                "chunk_id": 0,
                "highlights": "First highlights",
            },
        },
        {
            "text": "Second chunk of text",
            "metadata": {
                "source": "article-1",
                "chunk_id": 1,
                "highlights": "First highlights",
            },
        },
        {
            "text": "Third chunk from different article",
            "metadata": {
                "source": "article-2",
                "chunk_id": 0,
                "highlights": "Second highlights",
            },
        },
    ]


@pytest.fixture
def mock_embeddings():
    """Provide mock embeddings to avoid Ollama dependency."""
    mock = MagicMock()

    # Mock the embed_documents method to return dummy embeddings
    def embed_documents(texts: List[str]) -> List[List[float]]:
        """Return dummy embeddings for a list of texts."""
        # Return a dummy 384-dimensional embedding for each text
        return [[0.1] * 384 for _ in texts]

    # Mock the embed_query method to return a single dummy embedding
    def embed_query(text: str) -> List[float]:
        """Return a dummy embedding for a single text."""
        return [0.1] * 384

    mock.embed_documents = embed_documents
    mock.embed_query = embed_query

    return mock


@pytest.fixture
def temp_chroma_db(tmp_path):
    """Provide a temporary directory for ChromaDB testing."""
    db_path = tmp_path / "test_chroma_db"
    db_path.mkdir()
    return str(db_path)


@pytest.fixture(autouse=True)
def cleanup_test_db():
    """Clean up any test database files after tests."""
    yield
    # Cleanup code runs after each test
    # Remove test_chroma_db if it exists
    test_db_path = Path("./test_chroma_db")
    if test_db_path.exists():
        import shutil

        shutil.rmtree(test_db_path, ignore_errors=True)
