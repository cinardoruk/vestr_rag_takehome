"""
RAG Project - Main entry point.

This script loads the CNN/DailyMail dataset, chunks it, and indexes it into ChromaDB.
"""

import argparse

from src.consumer import consume_data
from src.query import query_rag


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Index CNN/DailyMail dataset into ChromaDB for RAG"
    )
    parser.add_argument(
        "--consume",
        action="consume_mode",
        help="Chunk, embed, and store data in vector store",
    )
    parser.add_argument(
        "--query",
        action="query_mode",
        help="Open",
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

    if args.mode == "consume":
        consume_data(args)
    elif args.mode == "generate":
        query_rag(args)


if __name__ == "__main__":
    main()
