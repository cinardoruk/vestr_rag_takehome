# args => Namespace(mode='generate', query=None, k=5)

from chromadb.config import Settings
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama

from src.config import EMBEDDING_MODEL, OLLAMA_BASE_URL, CHROMA_DB_PATH, LLM_MODEL

import chromadb.config
import sys

embedder = OllamaEmbeddings(
    model=EMBEDDING_MODEL,
    base_url=OLLAMA_BASE_URL,
)
vectorstore = Chroma(
    persist_directory=CHROMA_DB_PATH,
    embedding_function=embedder,
)


def query_rag(args):
    print(f"Querying vector store with: \n{args.query}")

    if args.query is not None:
        context = get_context_from_chroma(args.query)

        llm = ChatOllama(
            model=LLM_MODEL,
            temperature=0.3,  # 0.0 to 1.0 - controls randomness (lower = more focused)
            # num_predict=128,  # max tokens to generate (lower = faster)
            # top_k=40,  # limits vocabulary selection
            # top_p=0.9,  # nucleus sampling
            # repeat_penalty=1.1,  # penalizes repetition
        )

        query_result = generate_response(llm, args.query, context)

        print(query_result)

    else:
        # start_interactive_session()
        print("interactive_session coming soon")
        sys.exit(0)


def get_context_from_chroma(query: str) -> str:
    docs = vectorstore.similarity_search(query, k=5)

    context = "\n\n".join([doc.page_content for doc in docs])

    return context


def generate_response(llm, query, context):
    # 4. Generate response
    prompt = PromptTemplate.from_template(
        """Answer the question based on the context below.

    Context:
    {context}

    Question: {query}

    Answer:"""
    )

    output_parser = StrOutputParser()

    chain = prompt | llm | output_parser

    result = chain.invoke({"query": query, "context": context})

    return result
