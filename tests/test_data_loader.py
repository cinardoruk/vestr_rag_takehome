"""
Tests for data_loader module.
"""

import pytest
from pathlib import Path
from src.data_loader import (
    load_dataset,
    get_dataset_info,
    DatasetNotFoundError,
)


def test_load_dataset_nonexistent_path():
    """Test that loading from nonexistent path raises error."""
    with pytest.raises(DatasetNotFoundError, match="Dataset not found"):
        load_dataset("/nonexistent/path")


def test_load_dataset_invalid_split():
    """Test that invalid split name raises ValueError."""
    # This test requires a real dataset path
    # We'll skip it if the dataset doesn't exist
    dataset_path = "./data/cnn_dailymail"
    if not Path(dataset_path).exists():
        pytest.skip("Dataset not available")

    with pytest.raises(ValueError, match="Invalid split"):
        load_dataset(dataset_path, split="invalid_split")


def test_load_dataset_with_limit():
    """Test loading dataset with a limit."""
    dataset_path = "./data/cnn_dailymail"
    if not Path(dataset_path).exists():
        pytest.skip("Dataset not available")

    limit = 10
    dataset = load_dataset(dataset_path, split="train", limit=limit)
    assert len(dataset) == limit


def test_load_dataset_limit_exceeds_size():
    """Test that limit larger than dataset size returns full dataset."""
    dataset_path = "./data/cnn_dailymail"
    if not Path(dataset_path).exists():
        pytest.skip("Dataset not available")

    # Use a very large limit
    dataset = load_dataset(dataset_path, split="train", limit=999999999)
    # Should return the actual dataset size (limited to 5000 in the dataset)
    assert len(dataset) > 0


def test_load_dataset_negative_limit():
    """Test that negative limit raises ValueError."""
    dataset_path = "./data/cnn_dailymail"
    if not Path(dataset_path).exists():
        pytest.skip("Dataset not available")

    with pytest.raises(ValueError, match="Limit must be positive"):
        load_dataset(dataset_path, split="train", limit=-1)


def test_load_dataset_zero_limit():
    """Test that zero limit raises ValueError."""
    dataset_path = "./data/cnn_dailymail"
    if not Path(dataset_path).exists():
        pytest.skip("Dataset not available")

    with pytest.raises(ValueError, match="Limit must be positive"):
        load_dataset(dataset_path, split="train", limit=0)


def test_get_dataset_info_nonexistent_path():
    """Test that getting info from nonexistent path raises error."""
    with pytest.raises(DatasetNotFoundError, match="Dataset not found"):
        get_dataset_info("/nonexistent/path")


def test_get_dataset_info():
    """Test getting dataset information."""
    dataset_path = "./data/cnn_dailymail"
    if not Path(dataset_path).exists():
        pytest.skip("Dataset not available")

    info = get_dataset_info(dataset_path)

    # Should have train split at minimum
    assert "train" in info
    assert "features" in info["train"]
    assert "num_rows" in info["train"]

    # Check expected features
    assert "article" in info["train"]["features"]
    assert "highlights" in info["train"]["features"]
    assert "id" in info["train"]["features"]

    # Check that num_rows is positive
    assert info["train"]["num_rows"] > 0
