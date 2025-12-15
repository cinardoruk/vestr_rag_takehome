# Vestr RAG System

![RAG_architecture.png](./RAG_architecture.png)

A hybrid RAG (Retrieval-Augmented Generation) system combining BM25 keyword search and vector embeddings for enhanced semantic retrieval on CNN/DailyMail articles.

## Features

- **Hybrid Search**: BM25 + vector embeddings with RRF/weighted fusion
- **LLM-Generated Metadata**: Automatic keyword extraction per article
- **Local Inference**: Runs entirely on Ollama (no API costs)
- **Flexible Retrieval**: Choose between hybrid, BM25-only, or vector-only search

## Prerequisites

1. **Ollama** - Install from https://ollama.com
2. **Python 3.10+**
3. **uv** - Fast Python package installer

## Setup

### Automated Setup (Recommended)

Run the setup script to automatically install all dependencies:

```bash
./setup.sh
```

This will:
- Install Ollama and uv (if needed)
- Pull required models
- Create virtual environment
- Install Python dependencies
- Download dataset
- Validate environment

### Manual Setup

If you prefer manual installation:

```bash
# 1. Install and start Ollama
ollama serve

# 2. Pull required models
ollama pull llama3.2
ollama pull nomic-embed-text

# 3. Create virtual environment and install dependencies
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt

# 4. Configure environment (copy and edit .env)
cp .env.example .env
# Add your HF_TOKEN if needed

# 5. Download dataset
python data/getdata.py

# 6. Validate environment
python start.py setup
```

## Usage

### Index Data (Consume Mode)

```bash
# Test with 100 articles
python start.py consume --test

# Index 5000 articles (default)
python start.py consume

# Custom limit and batch size
python start.py consume --limit 1000 --batch-size 50
```

This creates:
- `./chroma_db/` - Vector store (ChromaDB)
- `./bm25_index.pkl` - BM25 keyword index

### Query (Generate Mode)

```bash
# Default (hybrid search with RRF fusion)
python start.py generate --query "What happened in the election?" --k 5

# Try different fusion methods
python start.py generate --query "climate change" --fusion weighted
python start.py generate --query "breaking news" --fusion bm25-only
python start.py generate --query "politics" --fusion vector-only
```

**Fusion methods:**
- `rrf` - Reciprocal Rank Fusion (default, best for most cases)
- `weighted` - 30% BM25 + 70% vector (tunable)
- `bm25-only` - Pure keyword matching
- `vector-only` - Pure semantic search

## Project Structure

```
src/
├── config.py          # Configuration management
├── data_loader.py     # Dataset loading
├── chunking.py        # Text chunking + keyword generation
├── indexing.py        # ChromaDB vector indexing
├── bm25_index.py      # BM25 keyword indexing
├── hybrid_search.py   # Hybrid retrieval with fusion
├── query.py           # RAG query interface
└── consumer.py        # Indexing pipeline orchestration

tests/                 # Pytest test suite
data/                  # CNN/DailyMail dataset
```

## Configuration

Edit `.env` to customize:

```bash
OLLAMA_BASE_URL=http://localhost:11434
EMBEDDING_MODEL=nomic-embed-text
LLM_MODEL=llama3.2
CHUNK_SIZE=800
CHUNK_OVERLAP=200
DATASET_PATH=./data/cnn_dailymail
CHROMA_DB_PATH=./chroma_db
```

## Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src --cov-report=html

# Run specific test file
pytest tests/test_chunking.py
```

## Reset Indices

```bash
# Delete indices and re-index
rm -rf ./chroma_db ./bm25_index.pkl
python start.py consume --test
```

## References

**General RAG**
- https://arxiv.org/abs/2407.01219

**ChromaDB**
- https://docs.trychroma.com/docs/overview/getting-started

**Hybrid Indexing and Retrieval**
- https://www.chitika.com/hybrid-retrieval-rag/
- https://weaviate.io/blog/hybrid-search-explained

**BM25 for Keyword Search**
- https://medium.com/@kimdoil1211/bm25-for-developers-a-guide-to-smarter-keyword-search-e6d83e8c8c8c
- https://huggingface.co/blog/xhluca/bm25s (alternative library)

**Tokenizers**
- https://github.com/huggingface/tokenizers
