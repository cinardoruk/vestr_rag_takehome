"""
RAG Project - Main entry point.

This script loads the CNN/DailyMail dataset, chunks it, and indexes it into ChromaDB.
"""

import argparse
import sys
from pathlib import Path

# Import our modules
from src.config import get_config
from src.data_loader import load_dataset, get_dataset_info
from src.chunking import ChunkingConfig, chunk_dataset, get_chunking_stats
from src.indexing import EmbeddingConfig, create_embeddings, index_chunks


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Index CNN/DailyMail dataset into ChromaDB for RAG"
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Test mode: only process 100 articles",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of articles to process (overrides --test)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=100,
        help="Batch size for indexing (default: 100)",
    )
    return parser.parse_args()


def main():
    """Main execution function."""
    # Parse arguments
    args = parse_args()

    # Determine article limit
    if args.limit is not None:
        limit = args.limit
    elif args.test:
        limit = 100
    else:
        limit = 5000  # Default limit from original code

    print("=" * 60)
    print("RAG Project - Dataset Indexing")
    print("=" * 60)

    # Load configuration
    try:
        config = get_config()
        config.display()
    except Exception as e:
        print(f"Error loading configuration: {e}")
        sys.exit(1)

    # Display dataset info
    print("\n" + "=" * 60)
    print("Dataset Information")
    print("=" * 60)
    try:
        dataset_info = get_dataset_info(config.dataset_path)
        for split_name, info in dataset_info.items():
            print(f"\n{split_name}:")
            print(f"  Features: {info['features']}")
            print(f"  Rows: {info['num_rows']:,}")
    except Exception as e:
        print(f"Error loading dataset info: {e}")
        sys.exit(1)

    # Load dataset
    print("\n" + "=" * 60)
    print(f"Loading Dataset (limit: {limit:,} articles)")
    print("=" * 60)
    try:
        dataset = load_dataset(
            config.dataset_path,
            split="train",
            limit=limit,
        )
        print(f"Loaded {len(dataset):,} articles")
    except Exception as e:
        print(f"Error loading dataset: {e}")
        sys.exit(1)

    # Chunk the dataset
    print("\n" + "=" * 60)
    print("Chunking Articles")
    print("=" * 60)
    try:
        chunking_config = ChunkingConfig(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
        )
        print(f"Chunk size: {chunking_config.chunk_size}")
        print(f"Chunk overlap: {chunking_config.chunk_overlap}")
        print(f"Separators: {chunking_config.separators}")

        chunks = chunk_dataset(dataset, chunking_config)
        print(f"\nCreated {len(chunks):,} chunks")

        # Display statistics
        stats = get_chunking_stats(dataset, chunks)
        print(f"\nChunking Statistics:")
        print(f"  Total articles: {stats['total_articles']:,}")
        print(f"  Total chunks: {stats['total_chunks']:,}")
        print(f"  Avg chunks/article: {stats['avg_chunks_per_article']:.2f}")
        print(f"  Avg chunk length: {stats['avg_chunk_length']:.0f} chars")
        print(f"  Min chunk length: {stats['min_chunk_length']} chars")
        print(f"  Max chunk length: {stats['max_chunk_length']} chars")
    except Exception as e:
        print(f"Error chunking dataset: {e}")
        sys.exit(1)

    # Index into ChromaDB
    print("\n" + "=" * 60)
    print("Indexing into ChromaDB")
    print("=" * 60)
    try:
        embedding_config = EmbeddingConfig(
            model=config.embedding_model,
            base_url=config.ollama_base_url,
        )
        print(f"Embedding model: {embedding_config.model}")
        print(f"Ollama URL: {embedding_config.base_url}")
        print(f"Batch size: {args.batch_size}")
        print(f"Persist directory: {config.chroma_db_path}")

        embeddings = create_embeddings(embedding_config)

        vectorstore = index_chunks(
            chunks=chunks,
            embeddings=embeddings,
            persist_directory=config.chroma_db_path,
            batch_size=args.batch_size,
            show_progress=True,
        )

        print(f"\n✓ Successfully indexed {len(chunks):,} chunks!")
    except Exception as e:
        print(f"\nError indexing chunks: {e}")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("Indexing Complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
