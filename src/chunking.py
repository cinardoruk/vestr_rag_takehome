"""
This module handles splitting articles into chunks with metadata.
"""

import src.config as config

from typing import List, Dict, Any
from datasets import Dataset
from langchain_text_splitters import RecursiveCharacterTextSplitter

import ollama
from tqdm import tqdm


def generate_keywords(article: str, num_keywords: int = 5) -> str:
    """Generate keywords from article text using LLM.

    Args:
        article: Full article text
        num_keywords: Number of keywords to generate

    Returns:
        Space-separated string of keywords
    """
    # Truncate to first 600 chars to save tokens and speed up
    article_preview = article[:600]

    prompt = f"""Extract exactly {num_keywords} keywords from this article.
Return ONLY the keywords as space-separated words, nothing else.

Article: {article_preview}

Keywords:"""

    response = ollama.generate(
        model=config.LLM_MODEL,
        prompt=prompt,
        options={
            "temperature": 0.3,  # More consistent extraction
            "num_predict": 50,  # Limit output length
        },
    )

    # Clean response (remove extra whitespace, newlines, etc)
    keywords = " ".join(response["response"].strip().split())

    return keywords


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

    # create additional metadata about the article using an llm
    keywords = generate_keywords(article["article"])

    # Create chunks with metadata
    for i, chunk_text in enumerate(split_text):
        chunks.append(
            {
                "text": chunk_text,
                "metadata": {
                    "source": article["id"],
                    "chunk_id": i,
                    "highlights": article["highlights"],
                    "keywords": keywords,
                },
            }
        )

    return chunks


def chunk_dataset(
    dataset: Dataset,
    chunk_size: int = 800,
    chunk_overlap: int = 200,
    separators: List[str] = None,
) -> List[Dict[str, Any]]:
    """
    Chunk an entire dataset of articles.

    Args:
        dataset: Dataset containing articles
        chunk_size: Size of each chunk in characters
        chunk_overlap: Number of characters to overlap between chunks
        separators: List of separators to use for splitting

    Returns:
        List of all chunks from all articles
    """
    if separators is None:
        separators = ["\n\n", "\n", ". ", " ", ""]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=separators,
    )

    print("Chunking articles...")
    all_chunks = []
    for article in tqdm(dataset):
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


def print_chunking_stats(stats: Dict):
    output = f"""
Chunking Statistics:
  Total articles: {stats["total_articles"]:,}
  Total chunks: {stats["total_chunks"]:,}
  Avg chunks/article: {stats["avg_chunks_per_article"]:.2f}
  Avg chunk length: {stats["avg_chunk_length"]:.0f} chars
  Min chunk length: {stats["min_chunk_length"]} chars
  Max chunk length: {stats["max_chunk_length"]} chars
"""
    print(output)
