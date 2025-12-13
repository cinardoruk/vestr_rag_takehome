"""
Vector database indexing utilities for the RAG project.

This module handles embedding and storing chunks in ChromaDB.
"""

from dataclasses import dataclass
from typing import List, Dict, Any, Optional
from pathlib import Path
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from tqdm import tqdm


@dataclass
class EmbeddingConfig:
    """Configuration for embeddings."""

    model: str = "nomic-embed-text"
    base_url: str = "http://localhost:11434"


def create_embeddings(config: EmbeddingConfig) -> OllamaEmbeddings:
    """
    Create an OllamaEmbeddings instance from config.

    Args:
        config: EmbeddingConfig object

    Returns:
        Configured embeddings object
    """
    return OllamaEmbeddings(
        model=config.model,
        base_url=config.base_url,
    )


def index_chunks(
    chunks: List[Dict[str, Any]],
    embeddings: OllamaEmbeddings,
    persist_directory: str,
    batch_size: int = 100,
    show_progress: bool = True,
) -> Chroma:
    """
    Index chunks into ChromaDB with batching.

    Args:
        chunks: List of chunk dictionaries with 'text' and 'metadata' keys
        embeddings: Embeddings object to use
        persist_directory: Directory to persist the vector store
        batch_size: Number of chunks to process per batch
        show_progress: Whether to show progress bar

    Returns:
        ChromaDB vectorstore
    """
    if not chunks:
        raise ValueError("Cannot index empty chunks list")

    # Extract texts and metadata
    texts = [c["text"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]

    vectorstore = None

    # Create iterator with optional progress bar
    iterator = range(0, len(texts), batch_size)
    if show_progress:
        iterator = tqdm(iterator, desc="Indexing chunks into ChromaDB")

    for i in iterator:
        batch_texts = texts[i : i + batch_size]
        batch_metadatas = metadatas[i : i + batch_size]

        if vectorstore is None:
            # Create vectorstore with the first batch
            vectorstore = Chroma.from_texts(
                texts=batch_texts,
                embedding=embeddings,
                metadatas=batch_metadatas,
                persist_directory=persist_directory,
            )
        else:
            # Add subsequent batches
            vectorstore.add_texts(texts=batch_texts, metadatas=batch_metadatas)

    return vectorstore


def load_vectorstore(
    persist_directory: str,
    embeddings: OllamaEmbeddings,
) -> Chroma:
    """
    Load an existing vectorstore from disk.

    Args:
        persist_directory: Directory where the vectorstore is persisted
        embeddings: Embeddings object to use

    Returns:
        Loaded vectorstore

    Raises:
        ValueError: If the persist directory doesn't exist
    """
    path = Path(persist_directory)

    if not path.exists():
        raise ValueError(
            f"Vectorstore not found at {persist_directory}. Please run indexing first."
        )

    return Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings,
    )


def get_vectorstore_stats(vectorstore: Chroma) -> Dict[str, Any]:
    """
    Get statistics about the vectorstore.

    Args:
        vectorstore: langchain-chroma.Chroma ChromaDB vectorstore

    Returns:
        Dictionary with statistics
    """
    # Get the collection
    collection = vectorstore._collection

    # Count documents
    count = collection.count()

    return {
        "total_documents": count,
        "persist_directory": vectorstore._persist_directory,
    }
