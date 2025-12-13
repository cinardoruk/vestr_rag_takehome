"""
Tests for chunking module.
"""

import pytest
from datasets import Dataset
from src.chunking import (
    ChunkingConfig,
    create_text_splitter,
    chunk_article,
    chunk_dataset,
    get_chunking_stats,
)


def test_chunking_config_defaults():
    """Test ChunkingConfig with default values."""
    config = ChunkingConfig()
    assert config.chunk_size == 800
    assert config.chunk_overlap == 200
    assert config.separators == ["\n\n", "\n", ". ", " ", ""]


def test_chunking_config_custom():
    """Test ChunkingConfig with custom values."""
    config = ChunkingConfig(
        chunk_size=1000,
        chunk_overlap=100,
        separators=["\n", " "],
    )
    assert config.chunk_size == 1000
    assert config.chunk_overlap == 100
    assert config.separators == ["\n", " "]


def test_chunking_config_validation_negative_size():
    """Test that negative chunk_size raises ValueError."""
    with pytest.raises(ValueError, match="chunk_size must be positive"):
        ChunkingConfig(chunk_size=-1)


def test_chunking_config_validation_negative_overlap():
    """Test that negative chunk_overlap raises ValueError."""
    with pytest.raises(ValueError, match="chunk_overlap must be non-negative"):
        ChunkingConfig(chunk_overlap=-1)


def test_chunking_config_validation_overlap_exceeds_size():
    """Test that chunk_overlap >= chunk_size raises ValueError."""
    with pytest.raises(ValueError, match="chunk_overlap.*must be less than"):
        ChunkingConfig(chunk_size=100, chunk_overlap=100)


def test_create_text_splitter():
    """Test creating a text splitter from config."""
    config = ChunkingConfig(chunk_size=500, chunk_overlap=50)
    splitter = create_text_splitter(config)

    assert splitter._chunk_size == 500
    assert splitter._chunk_overlap == 50


def test_chunk_article_basic():
    """Test chunking a single article."""
    config = ChunkingConfig(chunk_size=100, chunk_overlap=20)
    splitter = create_text_splitter(config)

    article = {
        "article": "This is a test article. " * 20,  # Long enough to create chunks
        "id": "test-123",
        "highlights": "Test highlights",
    }

    chunks = chunk_article(article, splitter)

    assert len(chunks) > 0
    assert all("text" in chunk for chunk in chunks)
    assert all("metadata" in chunk for chunk in chunks)

    # Check metadata
    for i, chunk in enumerate(chunks):
        assert chunk["metadata"]["source"] == "test-123"
        assert chunk["metadata"]["chunk_id"] == i
        assert chunk["metadata"]["highlights"] == "Test highlights"


def test_chunk_article_empty():
    """Test chunking an empty article."""
    config = ChunkingConfig()
    splitter = create_text_splitter(config)

    article = {
        "article": "",
        "id": "empty-123",
        "highlights": "Empty article",
    }

    chunks = chunk_article(article, splitter)

    # Empty article should produce no chunks or one empty chunk
    assert len(chunks) <= 1


def test_chunk_dataset():
    """Test chunking an entire dataset."""
    config = ChunkingConfig(chunk_size=100, chunk_overlap=20)

    # Create a small test dataset
    data = {
        "article": ["Article one. " * 20, "Article two. " * 20],
        "id": ["id-1", "id-2"],
        "highlights": ["Highlights 1", "Highlights 2"],
    }
    dataset = Dataset.from_dict(data)

    chunks = chunk_dataset(dataset, config)

    assert len(chunks) > 0
    # Should have chunks from both articles
    sources = {chunk["metadata"]["source"] for chunk in chunks}
    assert "id-1" in sources
    assert "id-2" in sources


def test_get_chunking_stats():
    """Test getting chunking statistics."""
    config = ChunkingConfig(chunk_size=100, chunk_overlap=20)

    data = {
        "article": ["Article one. " * 20, "Article two. " * 20],
        "id": ["id-1", "id-2"],
        "highlights": ["Highlights 1", "Highlights 2"],
    }
    dataset = Dataset.from_dict(data)

    chunks = chunk_dataset(dataset, config)
    stats = get_chunking_stats(dataset, chunks)

    assert stats["total_articles"] == 2
    assert stats["total_chunks"] == len(chunks)
    assert stats["avg_chunks_per_article"] > 0
    assert stats["avg_chunk_length"] > 0
    assert stats["min_chunk_length"] > 0
    assert stats["max_chunk_length"] > 0


def test_get_chunking_stats_empty():
    """Test stats with empty dataset."""
    data = {
        "article": [],
        "id": [],
        "highlights": [],
    }
    dataset = Dataset.from_dict(data)
    chunks = []

    stats = get_chunking_stats(dataset, chunks)

    assert stats["total_articles"] == 0
    assert stats["total_chunks"] == 0
    assert stats["avg_chunks_per_article"] == 0
    assert stats["avg_chunk_length"] == 0
