"""
Tests for indexing module.
"""

import pytest
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
from src.indexing import (
    index_chunks,
    get_vectorstore_stats,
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
        mock_chroma_class.return_value = mock_vectorstore

        vectorstore = index_chunks(
            sample_chunks,
            mock_embeddings,
            temp_chroma_db,
            batch_size=2,
            show_progress=False,
        )

        # Verify Chroma constructor was called to create/load vectorstore
        assert mock_chroma_class.called
        assert mock_chroma_class.call_args.kwargs["persist_directory"] == temp_chroma_db
        assert mock_chroma_class.call_args.kwargs["embedding_function"] == mock_embeddings

        # Verify add_texts was called for batches (3 chunks with batch_size=2 means 2 batches)
        assert mock_vectorstore.add_texts.called
        assert mock_vectorstore.add_texts.call_count == 2  # ceil(3/2) = 2 batches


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
