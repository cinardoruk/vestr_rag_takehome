"""
DatasetDict and Dataset loading utilities.

This module handles loading the CNN/DailyMail dataset from disk.
"""

from pathlib import Path
from typing import Optional, Dict
from datasets import DatasetDict, Dataset, load_from_disk


def load_dataset(
    dataset_path: str,
    split: str = "train",
    limit: Optional[int] = None,
) -> Dataset:
    """
    Load the CNN/DailyMail DatasetDict from disk.

    Args:
        dataset_path: Path to the dataset directory
        split: Which dataset in the DatasetDict to load ('train', 'validation', or 'test')
        limit: Maximum number of articles to load (None for all)

    Returns:
        Dataset object containing the requested data

    Raises:
        FileNotFoundError: If the dataset path doesn't exist
        ValueError: If the split name is invalid
    """
    path = Path(dataset_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {dataset_path}. "
            f"Please run getdata.py first to download the dataset."
        )

    try:
        dataset_dict: DatasetDict = load_from_disk(str(path))
    except Exception as e:
        raise FileNotFoundError(f"Failed to load dataset from {dataset_path}: {e}")

    if split not in dataset_dict:
        available_splits = list(dataset_dict.keys())
        raise ValueError(
            f"Invalid split '{split}'. Available splits: {available_splits}"
        )

    dataset = dataset_dict[split]

    if limit is not None:
        if limit <= 0:
            raise ValueError(f"Limit must be positive, got {limit}")
        dataset = dataset.select(range(min(limit, len(dataset))))

    return dataset


def get_dataset_info(dataset_path: str) -> dict:
    """
    Get information about the dataset without loading all data.

    Args:
        dataset_path: Path to the dataset directory

    Returns:
        Dictionary with dataset information (splits, features, num_rows)

    Raises:
        FileNotFoundError: If the dataset path doesn't exist
    """
    path = Path(dataset_path)

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {dataset_path}")

    try:
        dataset_dict: DatasetDict = load_from_disk(str(path))
    except Exception as e:
        raise FileNotFoundError(f"Failed to load dataset from {dataset_path}: {e}")

    info = {}
    for split_name, split_dataset in dataset_dict.items():
        info[split_name] = {
            "features": list(split_dataset.features.keys()),
            "num_rows": len(split_dataset),
        }

    return info


def print_dataset_info(dataset_info: Dict):
    for split_name, info in dataset_info.items():
        print(f"\n{split_name}:")
        print(f"  Features: {info['features']}")
        print(f"  Rows: {info['num_rows']:,}")

        info = f"""
{split_name}:
Features: {info["features"]}
Rows: {info["num_rows"]:,}
        """
        print(info)
