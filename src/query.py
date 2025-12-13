# args => Namespace(mode='generate', query=None, k=5)

from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama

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


def query_rag(args):
    print(f"Querying vector store with {args.query}")

    if args.query is not None:
        context = get_context_from_chroma(args.query)

        llm = ChatOllama(
            model=config.llm_model,
            temperature=0.5,  # 0.0 to 1.0 - controls randomness (lower = more focused)
            # num_predict=128,  # max tokens to generate (lower = faster)
            # top_k=40,  # limits vocabulary selection
            # top_p=0.9,  # nucleus sampling
            # repeat_penalty=1.1,  # penalizes repetition
        )

        query_result = generate_response(llm, args.query, context)

        print(query_result)

    else:
        start_interactive_session()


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
