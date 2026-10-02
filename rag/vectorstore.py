"""Vector store builder and manager using FAISS.

Loads local course documents, segments them into semantic chunks using
RecursiveCharacterTextSplitter, computes dense vectors with sentence-transformers,
and persists the FAISS index to disk.
"""

from pathlib import Path
import sys
from typing import List, Optional
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
from rag.embeddings import get_embeddings


def load_raw_documents(docs_dir: Path = config.DOCS_DIR) -> List[Document]:
    """Reads all text documents from the documents directory."""
    if not docs_dir.exists():
        raise FileNotFoundError(f"Documents directory not found at: {docs_dir}")

    doc_files = list(docs_dir.glob("*.txt"))
    if not doc_files:
        raise ValueError(f"No .txt documents found in {docs_dir}!")

    documents = []
    for file_path in doc_files:
        loader = TextLoader(str(file_path), encoding="utf-8")
        docs = loader.load()
        for d in docs:
            d.metadata["source"] = file_path.name
        documents.extend(docs)

    print(f"Loaded {len(documents)} raw document files from {docs_dir.name}/.")
    return documents


def split_documents(
    documents: List[Document],
    chunk_size: int = config.RAG_CHUNK_SIZE,
    chunk_overlap: int = config.RAG_CHUNK_OVERLAP,
) -> List[Document]:
    """Segments documents into overlapping chunks for retrieval."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Split {len(documents)} documents into {len(chunks)} chunks (chunk_size={chunk_size}, overlap={chunk_overlap}).")
    return chunks


def build_and_save_vectorstore(
    docs_dir: Path = config.DOCS_DIR,
    index_dir: Path = config.FAISS_INDEX_DIR,
) -> FAISS:
    """Builds the FAISS vector database from local documents and saves it to disk."""
    print("=" * 60)
    print("BUILDING FAISS VECTOR STORE INDEX")
    print("=" * 60)

    # 1. Load documents
    raw_docs = load_raw_documents(docs_dir)

    # 2. Chunk documents
    chunks = split_documents(raw_docs)

    # 3. Embed and Index
    embeddings = get_embeddings()
    print("Generating dense vector embeddings for all chunks...")
    vectorstore = FAISS.from_documents(chunks, embeddings)

    # 4. Save to disk
    index_dir.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(index_dir))
    print(f"FAISS index successfully saved to: {index_dir}")
    print("=" * 60)

    return vectorstore


def load_vectorstore(index_dir: Path = config.FAISS_INDEX_DIR) -> FAISS:
    """Loads an existing FAISS index from disk. Builds it if missing."""
    embeddings = get_embeddings()
    index_file = index_dir / "index.faiss"

    if not index_file.exists():
        print(f"FAISS index not found at {index_dir}. Auto-building now...")
        return build_and_save_vectorstore(index_dir=index_dir)

    vectorstore = FAISS.load_local(
        str(index_dir),
        embeddings,
        allow_dangerous_deserialization=True,
    )
    return vectorstore


if __name__ == "__main__":
    build_and_save_vectorstore()
