import sys
from langchain_ollama import OllamaEmbeddings
from src.util import print_header
from src.config import (
    DATASET_PATH,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    EMBEDDING_MODEL,
    OLLAMA_BASE_URL,
    CHROMA_DB_PATH,
)
from src.data_loader import load_dataset, get_dataset_info, print_dataset_info
from src.chunking import chunk_dataset, get_chunking_stats, print_chunking_stats
from src.indexing import index_chunks
from src.bm25_index import BM25Index


# args => Namespace(mode='consume', test=False, limit=None, batch_size=100)
def consume_data(args):
    # Determine article limit
    if args.limit is not None:
        limit = args.limit
    elif args.test:
        limit = 100
    else:
        limit = 5000

    print_header("RAG Consume Mode - Dataset Indexing")

    # Display dataset info
    print_header("Dataset Information")
    try:
        dataset_info = get_dataset_info(DATASET_PATH)
        print_dataset_info(dataset_info)
    except Exception as e:
        print(f"Error getting dataset info: {e}")

    # Load dataset
    print_header(f"Loading Dataset (limit: {limit:,} articles)")
    try:
        dataset = load_dataset(
            DATASET_PATH,
            split="train",
            limit=limit,
        )
        print(f"Loaded {len(dataset):,} articles")
    except Exception as e:
        print(f"Error loading dataset: {e}")
        sys.exit(1)

    # Chunk the dataset
    print_header("Chunking Articles")
    try:
        print(f"Chunk size: {CHUNK_SIZE}")
        print(f"Chunk overlap: {CHUNK_OVERLAP}")

        chunks = chunk_dataset(
            dataset,
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )
        print(f"\nCreated {len(chunks):,} chunks")

        # Display statistics
        stats = get_chunking_stats(dataset, chunks)
        print_chunking_stats(stats)
    except Exception as e:
        print(f"Error chunking dataset: {e}")
        sys.exit(1)

    # Index into ChromaDB
    print_header("Indexing into ChromaDB")
    try:
        print(f"Embedding model: {EMBEDDING_MODEL}")
        print(f"Ollama URL: {OLLAMA_BASE_URL}")
        print(f"Batch size: {args.batch_size}")
        print(f"Persist directory: {CHROMA_DB_PATH}")

        embeddings = OllamaEmbeddings(
            model=EMBEDDING_MODEL,
            base_url=OLLAMA_BASE_URL,
        )

        index_chunks(
            chunks=chunks,
            embeddings=embeddings,
            persist_directory=CHROMA_DB_PATH,
            batch_size=args.batch_size,
            show_progress=True,
        )

        print(f"\n✓ Successfully indexed {len(chunks):,} chunks into ChromaDB!")
    except Exception as e:
        print(f"\nError indexing chunks: {e}")
        sys.exit(1)

    # Build BM25 index
    print_header("Building BM25 Index")
    try:
        bm25_index = BM25Index(persist_path="./bm25_index.pkl")
        bm25_index.index_chunks(chunks, show_progress=True)
        bm25_index.save()
        print(f"\n✓ Successfully built BM25 index!")
    except Exception as e:
        print(f"\nError building BM25 index: {e}")
        sys.exit(1)

    print_header("Indexing Complete!")
