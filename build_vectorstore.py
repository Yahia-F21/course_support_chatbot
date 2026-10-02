"""Standalone script to build and re-index the FAISS vector database.

Run this script whenever you update, add, or edit files in `rag/documents/`.
"""

from pathlib import Path
import sys

# Ensure root is in path
sys.path.append(str(Path(__file__).resolve().parent))
from rag.vectorstore import build_and_save_vectorstore

if __name__ == "__main__":
    build_and_save_vectorstore()
