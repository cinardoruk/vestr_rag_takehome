"""
Tests for chunking module.
"""

import pytest
from datasets import Dataset
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.chunking import (
    chunk_article,
    chunk_dataset,
    get_chunking_stats,
)


def test_chunk_article_basic():
    """Test chunking a single article."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=100,
        chunk_overlap=20,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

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
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    article = {
        "article": "",
        "id": "empty-123",
        "highlights": "Empty article",
    }

    chunks = chunk_article(article, splitter)

    # Empty article should produce no chunks or one empty chunk
    assert len(chunks) <= 1


def test_chunk_dataset_with_defaults():
    """Test chunking an entire dataset with default parameters."""
    # Create a small test dataset
    data = {
        "article": ["Article one. " * 20, "Article two. " * 20],
        "id": ["id-1", "id-2"],
        "highlights": ["Highlights 1", "Highlights 2"],
    }
    dataset = Dataset.from_dict(data)

    chunks = chunk_dataset(dataset)  # Use defaults

    assert len(chunks) > 0
    # Should have chunks from both articles
    sources = {chunk["metadata"]["source"] for chunk in chunks}
    assert "id-1" in sources
    assert "id-2" in sources


def test_chunk_dataset_with_custom_params():
    """Test chunking dataset with custom chunk size and overlap."""
    data = {
        "article": ["Article one. " * 20, "Article two. " * 20],
        "id": ["id-1", "id-2"],
        "highlights": ["Highlights 1", "Highlights 2"],
    }
    dataset = Dataset.from_dict(data)

    chunks = chunk_dataset(
        dataset,
        chunk_size=100,
        chunk_overlap=20,
    )

    assert len(chunks) > 0
    sources = {chunk["metadata"]["source"] for chunk in chunks}
    assert "id-1" in sources
    assert "id-2" in sources


def test_chunk_dataset_with_custom_separators():
    """Test chunking with custom separators."""
    data = {
        "article": ["Article\n\none. " * 20, "Article\n\ntwo. " * 20],
        "id": ["id-1", "id-2"],
        "highlights": ["Highlights 1", "Highlights 2"],
    }
    dataset = Dataset.from_dict(data)

    chunks = chunk_dataset(
        dataset,
        chunk_size=100,
        chunk_overlap=20,
        separators=["\n\n", "\n"],
    )

    assert len(chunks) > 0


def test_get_chunking_stats():
    """Test getting chunking statistics."""
    data = {
        "article": ["Article one. " * 20, "Article two. " * 20],
        "id": ["id-1", "id-2"],
        "highlights": ["Highlights 1", "Highlights 2"],
    }
    dataset = Dataset.from_dict(data)

    chunks = chunk_dataset(dataset, chunk_size=100, chunk_overlap=20)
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
