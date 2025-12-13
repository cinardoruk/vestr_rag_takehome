# 1. Convert query to embedding (0.5s)
# 2. Vector similarity search (0.1s)
# 3. Retrieve top-k chunks (k=4)
# 4. Assemble context (~3200 chars)
# 5. Send to LLM with prompt (2-5s)

from typing import List
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

from src.config import get_config

config = get_config()

embedder = OllamaEmbeddings(
    model=config.embedding_model,
    base_url=config.ollama_base_url,
)
vectorstore = Chroma(
    persist_directory=config.chroma_db_path,
    embedding_function=embedder,
)


def query_vector_store(query: str) -> List[Document]:
    # create chromadb vectorstore object
    return vectorstore.similarity_search(query=query, k=2, filter=None)


def generate_response(llm, query, context):
    pass
