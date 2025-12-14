"""
Vector database indexing utilities for the RAG project.

This module handles embedding and storing chunks in ChromaDB.
"""

from typing import List, Dict, Any
from pathlib import Path
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from tqdm import tqdm


def index_chunks(
    chunks: List[Dict[str, Any]],
    embeddings: OllamaEmbeddings,
    persist_directory: str,
    batch_size: int = 100,
    show_progress: bool = True,
) -> Chroma:
    """
    Index chunks into ChromaDB in batches.

    If a vectorstore already exists at persist_directory, chunks will be added to it.
    Otherwise, a new vectorstore will be created.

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

    # Load existing vectorstore or create new empty one at persist_directory
    vectorstore = Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings,
    )

    # Create iterator with optional progress bar
    iterator = range(0, len(texts), batch_size)
    if show_progress:
        iterator = tqdm(iterator, desc="Indexing chunks into ChromaDB")

    # Add all chunks in batches
    for i in iterator:
        batch_texts = texts[i : i + batch_size]
        batch_metadatas = metadatas[i : i + batch_size]
        vectorstore.add_texts(texts=batch_texts, metadatas=batch_metadatas)

    return vectorstore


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
