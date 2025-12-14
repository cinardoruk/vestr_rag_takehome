"""BM25 indexing for keyword-based retrieval."""

from typing import List, Dict, Any
import pickle
from pathlib import Path
from rank_bm25 import BM25Okapi
from tqdm import tqdm


class BM25Index:
    """BM25 index for keyword-based search."""

    def __init__(self, persist_path: str = "./bm25_index.pkl"):
        self.persist_path = Path(persist_path)
        self.bm25 = None
        self.chunks = None

    def index_chunks(self, chunks: List[Dict[str, Any]], show_progress: bool = True):
        """
        Create BM25 index from chunks.

        Args:
            chunks: List of chunk dictionaries with 'text' and 'metadata' keys
            show_progress: Whether to show progress bar
        """
        print("Building BM25 index...")

        # Store chunks for later retrieval
        self.chunks = chunks

        # Tokenize all texts (simple whitespace split)
        tokenized_corpus = []

        iterator = chunks
        if show_progress:
            iterator = tqdm(chunks, desc="Tokenizing for BM25")

        for chunk in iterator:
            # Simple tokenization: lowercase + split
            # You could use more sophisticated tokenization here
            tokens = chunk["text"].lower().split()
            tokenized_corpus.append(tokens)

        # Build BM25 index
        self.bm25 = BM25Okapi(tokenized_corpus)

        print(f"BM25 index built with {len(chunks)} chunks")

    def search(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """
        Search using BM25.

        Args:
            query: Query string
            k: Number of results to return

        Returns:
            List of chunk dictionaries with scores
        """
        if self.bm25 is None:
            raise ValueError("Index not built. Call index_chunks() first.")

        # Tokenize query
        tokenized_query = query.lower().split()

        # Get BM25 scores
        scores = self.bm25.get_scores(tokenized_query)

        # Get top-k indices
        top_k_indices = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )[:k]

        # Return chunks with scores
        results = []
        for idx in top_k_indices:
            results.append(
                {"chunk": self.chunks[idx], "score": scores[idx], "index": idx}
            )

        return results

    def save(self):
        """Persist BM25 index to disk."""
        with open(self.persist_path, "wb") as f:
            pickle.dump({"bm25": self.bm25, "chunks": self.chunks}, f)
        print(f"BM25 index saved to {self.persist_path}")

    def load(self):
        """Load BM25 index from disk."""
        if not self.persist_path.exists():
            raise FileNotFoundError(f"No index found at {self.persist_path}")

        with open(self.persist_path, "rb") as f:
            data = pickle.load(f)
            self.bm25 = data["bm25"]
            self.chunks = data["chunks"]

        print(f"BM25 index loaded from {self.persist_path}")
