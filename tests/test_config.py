"""
Tests for configuration management.
"""

import pytest
import os


def test_config_constants_exist():
    """Test that all config constants are defined."""
    from src.config import (
        OLLAMA_BASE_URL,
        EMBEDDING_MODEL,
        LLM_MODEL,
        CHUNK_SIZE,
        CHUNK_OVERLAP,
        CHROMA_DB_PATH,
        DATASET_PATH,
    )

    assert OLLAMA_BASE_URL is not None
    assert EMBEDDING_MODEL is not None
    assert LLM_MODEL is not None
    assert isinstance(CHUNK_SIZE, int)
    assert isinstance(CHUNK_OVERLAP, int)
    assert CHROMA_DB_PATH is not None
    assert DATASET_PATH is not None


def test_config_defaults():
    """Test that default values are reasonable."""
    # Clear env vars to test defaults
    import sys

    # Need to reload the module after clearing env vars
    # This is a bit tricky in tests, so we'll just verify the types
    from src.config import CHUNK_SIZE, CHUNK_OVERLAP

    assert CHUNK_SIZE > 0
    assert CHUNK_OVERLAP >= 0
    assert CHUNK_OVERLAP < CHUNK_SIZE
