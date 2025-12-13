"""
Tests for indexing module.
"""

import pytest
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
from src.indexing import (
    EmbeddingConfig,
    create_embeddings,
    index_chunks,
    load_vectorstore,
    get_vectorstore_stats,
)


def test_embedding_config_defaults():
    """Test EmbeddingConfig with default values."""
    config = EmbeddingConfig()
    assert config.model == "nomic-embed-text"
    assert config.base_url == "http://localhost:11434"


def test_embedding_config_custom():
    """Test EmbeddingConfig with custom values."""
    config = EmbeddingConfig(
        model="custom-model",
        base_url="http://custom:8080",
    )
    assert config.model == "custom-model"
    assert config.base_url == "http://custom:8080"


def test_create_embeddings():
    """Test creating embeddings from config."""
    config = EmbeddingConfig(
        model="test-model",
        base_url="http://test:1234",
    )

    with patch("src.indexing.OllamaEmbeddings") as mock_embeddings:
        embeddings = create_embeddings(config)

        mock_embeddings.assert_called_once_with(
            model="test-model",
            base_url="http://test:1234",
        )


@pytest.mark.integration
def test_index_chunks_empty():
    """Test that indexing empty chunks raises error."""
    mock_embeddings = Mock()

    with pytest.raises(ValueError, match="Cannot index empty chunks list"):
        index_chunks([], mock_embeddings, "./test_db")


@pytest.mark.integration
def test_index_chunks_with_mock(sample_chunks, mock_embeddings, temp_chroma_db):
    """Test indexing chunks with mock embeddings."""
    with patch("src.indexing.Chroma") as mock_chroma_class:
        mock_vectorstore = MagicMock()
        mock_chroma_class.from_texts.return_value = mock_vectorstore

        vectorstore = index_chunks(
            sample_chunks,
            mock_embeddings,
            temp_chroma_db,
            batch_size=2,
            show_progress=False,
        )

        # Verify Chroma.from_texts was called for the first batch
        assert mock_chroma_class.from_texts.called

        # Verify texts and metadatas were extracted correctly
        call_args = mock_chroma_class.from_texts.call_args
        assert len(call_args.kwargs["texts"]) <= 2  # batch_size
        assert "metadatas" in call_args.kwargs
        assert call_args.kwargs["persist_directory"] == temp_chroma_db


@pytest.mark.integration
def test_load_vectorstore_nonexistent(mock_embeddings):
    """Test loading from nonexistent directory raises error."""
    with pytest.raises(ValueError, match="Vectorstore not found"):
        load_vectorstore("/nonexistent/path", mock_embeddings)


@pytest.mark.integration
def test_load_vectorstore(mock_embeddings, temp_chroma_db):
    """Test loading an existing vectorstore."""
    # Create the directory to simulate an existing vectorstore
    Path(temp_chroma_db).mkdir(parents=True, exist_ok=True)

    with patch("src.indexing.Chroma") as mock_chroma_class:
        mock_vectorstore = MagicMock()
        mock_chroma_class.return_value = mock_vectorstore

        vectorstore = load_vectorstore(temp_chroma_db, mock_embeddings)

        # Verify Chroma was called with correct arguments
        mock_chroma_class.assert_called_once_with(
            persist_directory=temp_chroma_db,
            embedding_function=mock_embeddings,
        )


@pytest.mark.integration
def test_get_vectorstore_stats():
    """Test getting vectorstore statistics."""
    # Create a mock vectorstore
    mock_vectorstore = MagicMock()
    mock_collection = MagicMock()
    mock_collection.count.return_value = 42
    mock_vectorstore._collection = mock_collection
    mock_vectorstore._persist_directory = "./test_db"

    stats = get_vectorstore_stats(mock_vectorstore)

    assert stats["total_documents"] == 42
    assert stats["persist_directory"] == "./test_db"
