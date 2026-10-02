"""Sentence-Transformers embedding module for RAG.

Uses the local 'all-MiniLM-L6-v2' model to map text chunks and user queries
into 384-dimensional dense semantic vectors. Runs completely locally on CPU.
"""

from typing import Optional
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.embeddings import Embeddings

_CACHED_EMBEDDINGS: Optional[Embeddings] = None


def get_embeddings(model_name: str = "all-MiniLM-L6-v2") -> Embeddings:
    """Returns a cached instance of HuggingFaceEmbeddings using all-MiniLM-L6-v2."""
    global _CACHED_EMBEDDINGS
    if _CACHED_EMBEDDINGS is None:
        print(f"Loading local embedding model: {model_name}...")
        _CACHED_EMBEDDINGS = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        print("Embedding model loaded successfully.")
    return _CACHED_EMBEDDINGS
