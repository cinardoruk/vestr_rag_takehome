"""
Text chunking utilities for the RAG project.

This module handles splitting articles into chunks with metadata.
"""

from dataclasses import dataclass
from typing import List, Dict, Any
from datasets import Dataset
from langchain_text_splitters import RecursiveCharacterTextSplitter


@dataclass
class ChunkingConfig:
    """Configuration for text chunking."""

    chunk_size: int = 800
    chunk_overlap: int = 200
    separators: List[str] = None

    def __post_init__(self):
        """Set default separators if not provided."""
        if self.separators is None:
            self.separators = ["\n\n", "\n", ". ", " ", ""]

        # Validate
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


def create_text_splitter(config: ChunkingConfig) -> RecursiveCharacterTextSplitter:
    """
    Create a RecursiveCharacterTextSplitter from config.

    Args:
        config: ChunkingConfig object

    Returns:
        Configured text splitter
    """
    return RecursiveCharacterTextSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        separators=config.separators,
    )


def chunk_article(
    article: Dict[str, Any],
    splitter: RecursiveCharacterTextSplitter,
) -> List[Dict[str, Any]]:
    """
    Chunk a single article into smaller pieces with metadata.

    Args:
        article: Dictionary with keys 'article', 'id', 'highlights'
        splitter: Text splitter to use

    Returns:
        List of chunk dictionaries with 'text' and 'metadata' keys
    """
    chunks = []

    # Split the article text
    split_text = splitter.split_text(article["article"])

    # Create chunks with metadata
    for i, chunk_text in enumerate(split_text):
        chunks.append(
            {
                "text": chunk_text,
                "metadata": {
                    "source": article["id"],
                    "chunk_id": i,
                    "highlights": article["highlights"],
                },
            }
        )

    return chunks


def chunk_dataset(
    dataset: Dataset,
    config: ChunkingConfig,
) -> List[Dict[str, Any]]:
    """
    Chunk an entire dataset of articles.

    Args:
        dataset: Dataset containing articles
        config: Chunking configuration

    Returns:
        List of all chunks from all articles
    """
    splitter = create_text_splitter(config)
    all_chunks = []

    for article in dataset:
        article_chunks = chunk_article(article, splitter)
        all_chunks.extend(article_chunks)

    return all_chunks


def get_chunking_stats(
    dataset: Dataset,
    chunks: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Get statistics about the chunking process.

    Args:
        dataset: Original dataset
        chunks: List of chunks produced

    Returns:
        Dictionary with statistics
    """
    total_articles = len(dataset)
    total_chunks = len(chunks)

    # Calculate average chunks per article
    avg_chunks_per_article = total_chunks / total_articles if total_articles > 0 else 0

    # Calculate average chunk length
    chunk_lengths = [len(chunk["text"]) for chunk in chunks]
    avg_chunk_length = sum(chunk_lengths) / len(chunk_lengths) if chunk_lengths else 0

    return {
        "total_articles": total_articles,
        "total_chunks": total_chunks,
        "avg_chunks_per_article": round(avg_chunks_per_article, 2),
        "avg_chunk_length": round(avg_chunk_length, 2),
        "min_chunk_length": min(chunk_lengths) if chunk_lengths else 0,
        "max_chunk_length": max(chunk_lengths) if chunk_lengths else 0,
    }
