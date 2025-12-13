import sys
from src.util import print_header
from src.config import (
    DATASET_PATH,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    EMBEDDING_MODEL,
    OLLAMA_BASE_URL,
    CHROMA_DB_PATH,
)
from src.data_loader import load_dataset, get_dataset_info
from src.chunking import ChunkingConfig, chunk_dataset, get_chunking_stats
from src.indexing import EmbeddingConfig, create_embeddings, index_chunks


# args => Namespace(mode='consume', test=False, limit=None, batch_size=100)
def consume_data(args):
    # Determine article limit
    if args.limit is not None:
        limit = args.limit
    elif args.test:
        limit = 100
    else:
        limit = 5000

    print_header("RAG Project - Dataset Indexing")

    # Display dataset info
    print_header("Dataset Information")
    try:
        dataset_info = get_dataset_info(DATASET_PATH)
        for split_name, info in dataset_info.items():
            print(f"\n{split_name}:")
            print(f"  Features: {info['features']}")
            print(f"  Rows: {info['num_rows']:,}")
    except Exception as e:
        print(f"Error loading dataset info: {e}")
        sys.exit(1)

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
        chunking_config = ChunkingConfig(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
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
    print_header("Indexing into ChromaDB")
    try:
        embedding_config = EmbeddingConfig(
            model=EMBEDDING_MODEL,
            base_url=OLLAMA_BASE_URL,
        )
        print(f"Embedding model: {embedding_config.model}")
        print(f"Ollama URL: {embedding_config.base_url}")
        print(f"Batch size: {args.batch_size}")
        print(f"Persist directory: {CHROMA_DB_PATH}")

        embeddings = create_embeddings(embedding_config)

        vectorstore = index_chunks(
            chunks=chunks,
            embeddings=embeddings,
            persist_directory=CHROMA_DB_PATH,
            batch_size=args.batch_size,
            show_progress=True,
        )

        print(f"\n✓ Successfully indexed {len(chunks):,} chunks!")
    except Exception as e:
        print(f"\nError indexing chunks: {e}")
        sys.exit(1)

    print_header("Indexing Complete!")
