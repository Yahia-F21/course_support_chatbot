"""RAG Retriever module.

Loads the FAISS index and retrieves top-k semantically relevant chunks
for a given student query, with similarity scores and source attribution.
"""

from pathlib import Path
import sys
from typing import List, Tuple
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
from rag.vectorstore import load_vectorstore


def get_retriever(k: int = 3) -> VectorStoreRetriever:
    """Returns a LangChain retriever interface with top-k similarity search."""
    vectorstore = load_vectorstore(config.FAISS_INDEX_DIR)
    return vectorstore.as_retriever(search_kwargs={"k": k})


def retrieve_relevant_documents(query: str, k: int = 3) -> List[Tuple[Document, float]]:
    """Retrieves top-k documents along with their L2 distance / similarity score."""
    vectorstore = load_vectorstore(config.FAISS_INDEX_DIR)
    # FAISS similarity_search_with_score returns (doc, distance)
    # Lower distance = higher similarity
    results = vectorstore.similarity_search_with_score(query, k=k)
    return results


def retrieve_context(query: str, k: int = 3) -> str:
    """Retrieves and formats top-k relevant knowledge base chunks into a single context string."""
    results = retrieve_relevant_documents(query, k=k)
    if not results:
        return "No relevant course documentation found."

    formatted_chunks = []
    for idx, (doc, score) in enumerate(results, start=1):
        source = doc.metadata.get("source", "knowledge_base")
        snippet = doc.page_content.strip()
        formatted_chunks.append(f"--- Document Chunk {idx} [Source: {source}] ---\n{snippet}")

    return "\n\n".join(formatted_chunks)


if __name__ == "__main__":
    sample_query = "What happens if I submit my project 2 days late?"
    print(f"Query: '{sample_query}'\n")
    print(retrieve_context(sample_query, k=2))
