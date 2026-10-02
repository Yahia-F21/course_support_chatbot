"""Central configuration file for the Multi-Agent University Course Support Chatbot.

Defines project directory paths, deep-learning hyperparameters, confidence thresholds,
and model settings.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Base paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
DOCS_DIR = BASE_DIR / "rag" / "documents"
FAISS_INDEX_DIR = BASE_DIR / "faiss_index"

# Ensure runtime directories exist
for directory in [DATA_DIR, MODELS_DIR, REPORTS_DIR, DOCS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Load environment variables (.env)
load_dotenv(BASE_DIR / ".env")

# Set Hugging Face mirror for regions/networks where huggingface.co is connection-reset
if "HF_ENDPOINT" not in os.environ:
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# Model checkpoints & artifacts
MODEL_CHECKPOINT_PATH = MODELS_DIR / "classifier.pt"
CONFUSION_MATRIX_PATH = REPORTS_DIR / "confusion_matrix.png"

# Supported Intents
INTENT_CLASSES = ["grading", "deadlines", "technical", "general"]
INTENT2ID = {intent: idx for idx, intent in enumerate(INTENT_CLASSES)}
ID2INTENT = {idx: intent for idx, intent in enumerate(INTENT_CLASSES)}

# Deep Learning Hyperparameters (LSTM / GRU)
VOCAB_PAD_TOKEN = "<pad>"
VOCAB_UNK_TOKEN = "<unk>"
PAD_IDX = 0
UNK_IDX = 1

EMBEDDING_DIM = 100
HIDDEN_DIM = 128
NUM_CLASSES = len(INTENT_CLASSES)
DROPOUT = 0.3
MAX_SEQ_LEN = 32
BATCH_SIZE = 16
LEARNING_RATE = 2e-3
NUM_EPOCHS = 35
RNN_TYPE = "GRU"  # Options: "LSTM" or "GRU"
BIDIRECTIONAL = True

# Router Configuration
CONFIDENCE_THRESHOLD = 0.60
DEFAULT_FALLBACK_INTENT = "general"

# LLM Configuration
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")

# RAG & Embedding Configuration
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
RAG_CHUNK_SIZE = 400
RAG_CHUNK_OVERLAP = 50
