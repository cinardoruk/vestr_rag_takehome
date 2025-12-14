"""Hybrid search combining BM25 and vector search."""

from typing import List, Dict, Any
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from src.bm25_index import BM25Index
from src.config import CHROMA_DB_PATH, EMBEDDING_MODEL, OLLAMA_BASE_URL


def reciprocal_rank_fusion(results_list: List[List[Dict]], k: int = 60) -> List[Dict]:
    """
    Reciprocal Rank Fusion (RRF) to combine multiple ranked lists.

    RRF formula: score = sum(1 / (k + rank)) for each result list

    Args:
        results_list: List of ranked result lists from different sources
        k: Constant (typically 60) to prevent high ranks from dominating

    Returns:
        Fused and re-ranked results
    """
    # Track scores for each unique chunk
    fused_scores = {}

    for results in results_list:
        for rank, result in enumerate(results, start=1):
            # Use chunk text or ID as unique identifier
            chunk_id = (
                result["chunk"]["metadata"]["source"]
                + "_"
                + str(result["chunk"]["metadata"]["chunk_id"])
            )

            # RRF score
            score = 1.0 / (k + rank)

            if chunk_id in fused_scores:
                fused_scores[chunk_id]["score"] += score
            else:
                fused_scores[chunk_id] = {"chunk": result["chunk"], "score": score}

    # Sort by fused score
    fused_results = sorted(
        fused_scores.values(), key=lambda x: x["score"], reverse=True
    )

    return fused_results


def weighted_combination(
    bm25_results: List[Dict],
    vector_results: List[Dict],
    bm25_weight: float = 0.3,
    vector_weight: float = 0.7,
) -> List[Dict]:
    """
    Combine BM25 and vector results with weighted scores.

    Args:
        bm25_results: Results from BM25 search
        vector_results: Results from vector search
        bm25_weight: Weight for BM25 scores (0-1)
        vector_weight: Weight for vector scores (0-1)

    Returns:
        Combined and re-ranked results
    """
    # Normalize and combine scores
    combined_scores = {}

    # Process BM25 results
    if bm25_results:
        max_bm25 = max(r["score"] for r in bm25_results)
        for result in bm25_results:
            chunk_id = (
                result["chunk"]["metadata"]["source"]
                + "_"
                + str(result["chunk"]["metadata"]["chunk_id"])
            )
            normalized_score = (result["score"] / max_bm25) if max_bm25 > 0 else 0

            combined_scores[chunk_id] = {
                "chunk": result["chunk"],
                "score": normalized_score * bm25_weight,
            }

    # Process vector results
    if vector_results:
        max_vector = max(r["score"] for r in vector_results)
        for result in vector_results:
            chunk_id = (
                result["chunk"]["metadata"]["source"]
                + "_"
                + str(result["chunk"]["metadata"]["chunk_id"])
            )
            normalized_score = (result["score"] / max_vector) if max_vector > 0 else 0

            if chunk_id in combined_scores:
                combined_scores[chunk_id]["score"] += normalized_score * vector_weight
            else:
                combined_scores[chunk_id] = {
                    "chunk": result["chunk"],
                    "score": normalized_score * vector_weight,
                }

    # Sort by combined score
    combined_results = sorted(
        combined_scores.values(), key=lambda x: x["score"], reverse=True
    )

    return combined_results


class HybridRetriever:
    """Hybrid retriever combining BM25 and vector search."""

    def __init__(
        self,
        chroma_db_path: str = CHROMA_DB_PATH,
        bm25_index_path: str = "./bm25_index.pkl",
        fusion_method: str = "rrf",  # "rrf" or "weighted"
    ):
        self.fusion_method = fusion_method

        # Initialize BM25
        self.bm25_index = BM25Index(persist_path=bm25_index_path)
        self.bm25_index.load()

        # Initialize vector store
        embeddings = OllamaEmbeddings(
            model=EMBEDDING_MODEL, base_url=OLLAMA_BASE_URL
        )
        self.vectorstore = Chroma(
            persist_directory=chroma_db_path, embedding_function=embeddings
        )

    def search(self, query: str, k: int = 5) -> List[Dict]:
        """
        Hybrid search combining BM25 and vector search.

        Args:
            query: Query string
            k: Number of final results to return

        Returns:
            Top-k fused results
        """
        # Get more results from each method (2x) to ensure good fusion
        search_k = k * 2

        # BM25 search
        bm25_results = self.bm25_index.search(query, k=search_k)

        # Vector search with scores
        vector_docs = self.vectorstore.similarity_search_with_score(query, k=search_k)
        vector_results = [
            {
                "chunk": {"text": doc.page_content, "metadata": doc.metadata},
                "score": score,
            }
            for doc, score in vector_docs
        ]

        # Combine results
        if self.fusion_method == "rrf":
            fused_results = reciprocal_rank_fusion([bm25_results, vector_results])
        elif self.fusion_method == "weighted":
            fused_results = weighted_combination(bm25_results, vector_results)
        elif self.fusion_method == "bm25-only":
            fused_results = bm25_results
        elif self.fusion_method == "vector-only":
            fused_results = vector_results
        else:
            # Default to RRF
            fused_results = reciprocal_rank_fusion([bm25_results, vector_results])

        # Return top-k
        return fused_results[:k]
