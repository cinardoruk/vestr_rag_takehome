"""
Vestr RAG Assignment - Main entry point.

This script is a RAG CLI application for consuming data into a vector store and BM25 index, or retrieving relevant documents from these to enhance a prompt to an llm.

"""

import argparse

from src.consumer import consume_data
from src.query import query_rag
from src.validate_environment import validate_environment


# argparse gives us basic cli features for arguments out of the box
def parse_args():
    """Parse command line arguments."""

    parser = argparse.ArgumentParser(description="a CLI RAG application")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    # Consume mode
    consume_parser = subparsers.add_parser(
        "consume", help="Index data into vector store"
    )
    consume_parser.add_argument("--test", action="store_true")
    consume_parser.add_argument("--limit", type=int)
    consume_parser.add_argument("--batch-size", type=int, default=100)

    # Generate mode
    generate_parser = subparsers.add_parser("generate", help="Query the RAG system")
    generate_parser.add_argument(
        "--query",
        type=str,
        help="Query text (optional, uses interactive mode if omitted)",
    )
    generate_parser.add_argument(
        "--k", type=int, default=5, help="Number of chunks to retrieve"
    )
    generate_parser.add_argument(
        "--fusion",
        type=str,
        default="rrf",
        choices=["rrf", "weighted", "vector-only", "bm25-only"],
        help="Fusion method for hybrid search (default: rrf)",
    )
    # Environment Validation
    setup_parser = subparsers.add_parser(
        "setup",
        help="Validate system environment including ollama, llms, dataset, and python packages.",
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
    elif args.mode == "setup":
        validate_environment()


if __name__ == "__main__":
    main()
