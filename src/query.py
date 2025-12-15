from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama

from src.config import EMBEDDING_MODEL, OLLAMA_BASE_URL, CHROMA_DB_PATH, LLM_MODEL
from src.hybrid_search import HybridRetriever

from src.util import print_header

import sys


# args => Namespace(mode='generate', query=None, k=5, fusion='rrf')
def query_rag(args):
    print(f"Querying with: {args.query}\n")

    if args.query is not None:
        # Get fusion method from args (use getattr to default to 'rrf' if not provided)
        fusion_method = getattr(args, "fusion", "rrf")

        print(f"Using hybrid search (fusion: {fusion_method})...")

        # Use hybrid retriever
        retriever = HybridRetriever(fusion_method=fusion_method)
        results = retriever.search(args.query, k=args.k)

        # Extract text for context
        context = "\n\n".join([r["chunk"]["text"] for r in results])

        # Show what was retrieved
        print(f"\nRetrieved {len(results)} chunks:")
        for i, r in enumerate(results[:3], 1):
            source = r["chunk"]["metadata"]["source"]
            chunk_id = r["chunk"]["metadata"]["chunk_id"]
            print(
                f"  {i}. Score: {r['score']:.4f} | Source: {source} (chunk {chunk_id})"
            )

        print_header("GENERATING RESPONSE")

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
        print("\n" + "=" * 70)

    else:
        # start_interactive_session()
        print("interactive_session coming soon")
        sys.exit(0)


# k is number of results to return from similarity_search
def get_context_from_chroma(query: str, k: int) -> str:
    embedder = OllamaEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=OLLAMA_BASE_URL,
    )
    vectorstore = Chroma(
        persist_directory=CHROMA_DB_PATH,
        embedding_function=embedder,
    )

    docs = vectorstore.similarity_search(query, k=k)

    context = "\n\n".join([doc.page_content for doc in docs])

    return context


def generate_response(llm, query, context):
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
