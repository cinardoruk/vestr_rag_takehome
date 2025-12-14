# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a Retrieval-Augmented Generation (RAG) system built with LangChain and ChromaDB. It indexes CNN/DailyMail articles into a vector database and enables semantic search with LLM-enhanced responses via Ollama.

## Development Setup

### Environment Setup
```bash
# Create virtual environment and install dependencies
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt

# Download dataset (requires HF_TOKEN in .env)
python data/getdata.py

# Validate environment (checks Ollama, models, dependencies, dataset)
python start.py setup
```

### Prerequisites
- Python 3.10+
- Ollama running locally (default: http://localhost:11434)
- Required Ollama models: `nomic-embed-text` (embeddings), `llama3.2` (LLM)
- Install models: `ollama pull nomic-embed-text && ollama pull llama3.2`

### Configuration
Copy `.env.example` to `.env` and configure:
- `OLLAMA_BASE_URL`: Ollama server URL
- `EMBEDDING_MODEL`: Ollama embedding model name
- `LLM_MODEL`: Ollama LLM model name
- `CHUNK_SIZE`: Text chunk size (default: 800)
- `CHUNK_OVERLAP`: Chunk overlap size (default: 200)
- `DATASET_PATH`: Path to CNN/DailyMail dataset
- `CHROMA_DB_PATH`: ChromaDB persistence directory
- `HF_TOKEN`: HuggingFace token for dataset downloads

## Running the Application

The main entry point is `start.py` with three modes:

### 1. Consume Mode (Indexing)
Index articles into ChromaDB vector store:
```bash
# Index 5000 articles (default)
python start.py consume

# Test mode (100 articles)
python start.py consume --test

# Custom limit and batch size
python start.py consume --limit 1000 --batch-size 50
```

### 2. Generate Mode (Querying)
Query the RAG system:
```bash
# Query with default k=5 chunks
python start.py generate --query "What happened in the election?"

# Retrieve more chunks
python start.py generate --query "Summarize climate news" --k 10
```

### 3. Setup Mode (Validation)
Validate environment setup:
```bash
python start.py setup
```

## Testing

```bash
# Run all tests
pytest

# Run specific test file
pytest tests/test_chunking.py

# Run with coverage
pytest --cov=src --cov-report=html

# Run single test
pytest tests/test_indexing.py::test_index_chunks_basic
```

## Architecture

### Data Flow
1. **Data Loading** (`data_loader.py`): Loads CNN/DailyMail DatasetDict from disk
2. **Chunking** (`chunking.py`): Splits articles using RecursiveCharacterTextSplitter
3. **Indexing** (`indexing.py`): Embeds chunks with Ollama and stores in ChromaDB
4. **Querying** (`query.py`): Retrieves relevant chunks and generates LLM responses

### Module Responsibilities

**`src/config.py`**: Central configuration management
- Loads environment variables via dotenv
- Exports typed config constants
- Disables ChromaDB telemetry

**`src/data_loader.py`**: Dataset loading
- `load_dataset()`: Loads specific split (train/validation/test) with optional limit
- `get_dataset_info()`: Returns metadata without loading full dataset
- Validates dataset path and split names

**`src/chunking.py`**: Text chunking
- `chunk_article()`: Chunks single article with metadata preservation
- `chunk_dataset()`: Chunks entire dataset using RecursiveCharacterTextSplitter
- `get_chunking_stats()`: Provides statistics (avg chunks/article, chunk lengths)
- Default separators: `["\n\n", "\n", ". ", " ", ""]`

**`src/indexing.py`**: Vector database operations
- `index_chunks()`: Batch indexes chunks into ChromaDB (creates or appends to existing)
- `get_vectorstore_stats()`: Returns vectorstore metadata
- Uses langchain-chroma for ChromaDB integration

**`src/query.py`**: RAG query interface
- `query_rag()`: Main entry point for querying
- `get_context_from_chroma()`: Performs similarity search (returns top k chunks)
- `generate_response()`: LLM response generation with prompt template
- Uses LangChain LCEL (prompt | llm | output_parser)

**`src/consumer.py`**: Orchestrates indexing pipeline
- `consume_data()`: Runs full pipeline (load → chunk → index)
- Handles argument parsing (test mode, limits, batch size)
- Provides progress reporting and error handling

**`src/validate_environment.py`**: Environment validation
- Checks Python version (3.10+)
- Verifies Ollama is running and models are installed
- Validates Python dependencies and dataset presence

**`src/util.py`**: Shared utilities
- `print_header()`: Formatted console output

### Key Data Structures

**Chunk Format** (used throughout pipeline):
```python
{
    "text": str,  # Chunk content
    "metadata": {
        "source": str,      # Article ID
        "chunk_id": int,    # Chunk index within article
        "highlights": str   # Article highlights/summary
    }
}
```

**Dataset Schema** (CNN/DailyMail):
- `article`: Full article text
- `id`: Unique article identifier
- `highlights`: Article summary/highlights

### ChromaDB Details
- Persistence directory: `./chroma_db` (configurable)
- Embedding function: OllamaEmbeddings (wraps Ollama API)
- Collection handling: Automatically loads existing or creates new
- Batch processing prevents memory issues on large datasets

## Important Implementation Notes

### ChromaDB Telemetry
ChromaDB telemetry MUST be disabled before any chromadb imports. This is handled in two places:
1. `start.py`: Sets `os.environ["ANONYMIZED_TELEMETRY"] = "False"` at module top
2. `config.py`: Sets environment variable after import

### Chunk Metadata
All chunks preserve source article metadata (`source`, `chunk_id`, `highlights`). This enables:
- Tracing chunks back to source articles
- Reconstructing article context from chunks
- Filtering/grouping chunks by article

### Batch Processing
Indexing uses batches (default 100) to:
- Prevent memory overflow on large datasets
- Show progress with tqdm
- Allow resume on failure (vectorstore appends)

### LangChain Integration
The project uses LangChain's modular components:
- `RecursiveCharacterTextSplitter`: Intelligent text chunking
- `OllamaEmbeddings`: Embedding generation
- `Chroma`: Vector store wrapper
- `ChatOllama`: LLM interface
- `PromptTemplate`: Templated prompts
- LCEL chains: `prompt | llm | output_parser`

### Testing Strategy
Tests use fixtures from `tests/conftest.py`:
- `sample_article`: Single article for unit tests
- `sample_dataset`: HuggingFace Dataset with 3 articles
- `sample_chunks`: Pre-chunked data
- `mock_embeddings`: Mock embeddings to avoid Ollama dependency
- `temp_chroma_db`: Temporary ChromaDB directory
- `cleanup_test_db`: Auto-cleanup after tests

Tests should NOT require Ollama running - use mock_embeddings fixture.

## Development Workflow

### Adding New Features
1. Update relevant module in `src/`
2. Add configuration to `config.py` if needed
3. Update CLI arguments in `start.py` if needed
4. Write tests in `tests/` using existing fixtures
5. Run tests to verify: `pytest`

### Modifying Chunking Strategy
- Edit `chunking.py::chunk_dataset()`
- Adjust `separators` parameter or add custom logic
- Update tests in `tests/test_chunking.py`

### Changing Vector Store
- Replace langchain-chroma imports in `indexing.py` and `query.py`
- Update `index_chunks()` to use new vector store API
- Modify `get_context_from_chroma()` in `query.py`
- Update tests to mock new vector store

### Customizing Prompts
- Edit `query.py::generate_response()`
- Modify `PromptTemplate.from_template()` content
- Consider adding prompt templates to config

## Common Issues

### "Dataset not found" error
Run `python data/getdata.py` to download CNN/DailyMail dataset (requires HF_TOKEN in .env)

### Ollama connection errors
- Verify Ollama is running: `ollama serve`
- Check OLLAMA_BASE_URL in .env matches Ollama server
- Ensure required models are pulled: `ollama list`

### ChromaDB persistence issues
- ChromaDB persists to `CHROMA_DB_PATH` directory
- Delete `./chroma_db` to reset vector store
- Batch size too large may cause memory issues (reduce `--batch-size`)

### Import errors
- Ensure virtual environment is activated: `source .venv/bin/activate`
- Reinstall dependencies: `uv pip install -r requirements.txt`

## Codebase Patterns

- All modules use docstrings with Google-style argument documentation
- Configuration is centralized in `config.py` (no hardcoded values)
- Error handling includes informative messages with suggested fixes
- Progress is shown for long-running operations (tqdm)
- Statistics and summaries are printed after major operations
- Tests use pytest fixtures for consistent test data
