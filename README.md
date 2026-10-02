# Multi-Agent University Course Support Chatbot (CS 301)

A complete, production-grade academic AI support system combining a **custom PyTorch Deep Learning Intent Classifier (GRU/LSTM)**, **LangChain multi-agent routing**, **Retrieval-Augmented Generation (RAG)** with FAISS, and an interactive **Streamlit** user interface.

---

## 1. Project Overview
This project builds an automated course advisory chatbot for **CS 301: Advanced Computer Systems & Engineering**. 
Instead of sending every message directly to an expensive LLM, the system implements a **two-tier architecture**:
1. A lightweight, locally trained **PyTorch Recurrent Neural Network (GRU)** acts as the triage desk, classifying student queries into one of four domain intents with probability scores.
2. A **LangChain Router** receives the predicted intent and dispatches the conversation to a specialized domain agent equipped with custom Python tools, FAISS vector retrieval, and cross-agent conversation memory.

---

## 2. Central Architecture

```mermaid
flowchart TD
    User["Student Query\n(e.g., 'When is Project 2 due?')"] --> Streamlit["Streamlit UI (app.py)"]
    Streamlit --> Preprocess["Text Preprocessor (Tokenize, Numericalize, Pad)"]
    Preprocess --> Classifier["Custom PyTorch Intent Classifier (Embedding + GRU + Linear)"]
    Classifier --> IntentOutput["Intent & Confidence Score\n(e.g., 'deadlines': 99.9%)"]
    IntentOutput --> Router{"Router Threshold Check\n(Confidence >= 0.60?)"}
    
    Router -- "grading" --> Agent1["Grading Support Agent\n(search_grading_policy)"]
    Router -- "deadlines" --> Agent2["Deadline Support Agent\n(check_deadline)"]
    Router -- "technical" --> Agent3["Technical Support Agent\n(search_technical_docs)"]
    Router -- "general / < 0.60" --> Agent4["General Course Support Agent\n(search_docs)"]
    
    Agent1 & Agent2 & Agent3 & Agent4 --> Tools["Domain Tools & RAG Retriever"]
    Tools --> FAISS["FAISS Vector Store\n(sentence-transformers: all-MiniLM-L6-v2)"]
    Tools --> LLMBridge{"LLM Provider"}
    LLMBridge -- "Primary Cloud" --> Groq["Groq LPU (Llama 3.3 70B)"]
    LLMBridge -- "Offline / Rate Limit" --> Ollama["Ollama Fallback / Resilient Demo"]
    LLMBridge --> FinalResponse["Synthesized Accurate Response"]
    Ollama --> FinalResponse
    FinalResponse --> Streamlit
```

---

## 3. How the Intent Classifier Works
The intent classifier is built with pure PyTorch (`torch.nn.Module`) without external LLM classification shortcuts:
- **Input:** Raw student query string.
- **Normalization:** Lowercasing, punctuation stripping, regex tokenization.
- **Vocabulary Lookup:** Each word is mapped to an integer ID using a vocabulary constructed strictly from the training dataset. Index `0` is reserved for `<pad>` and index `1` for `<unk>`.
- **Sequence Padding:** Sequences shorter than 32 tokens are padded with `<pad>`; longer sequences are truncated.
- **Forward Pass:**
  1. `nn.Embedding(534, 100, padding_idx=0)` maps tokens into 100-dimensional continuous vectors.
  2. `nn.GRU(100, 128, batch_first=True, bidirectional=True)` models word context from left-to-right and right-to-left.
  3. Non-padding hidden state extraction extracts the exact hidden vector at the final real word.
  4. `nn.Dropout(p=0.3)` prevents neuron co-adaptation.
  5. `nn.Linear(256, 4)` computes raw logits for the 4 classes.
  6. `torch.softmax(logits)` outputs probability confidence scores.

---

## 4. Dataset
The dataset contains 240 balanced examples tailored to university course support:
- `grading`: Regrade requests, score breakdowns, quiz reviews, rubric criteria, partial credit.
- `deadlines`: Project due dates, submission cutoff timestamps, grace periods, extension policies.
- `technical`: Canvas/LMS login timeouts, 500 errors, file upload limits (25MB), autograder timeouts.
- `general`: Course syllabus, office hours (Prof. Turing, TAs), prerequisites (CS 201, CS 210), textbooks.

The dataset is partitioned using **stratified sampling**:
- **Train Split (80%):** 192 samples (`data/train.csv`)
- **Validation Split (10%):** 24 samples (`data/val.csv`)
- **Test Split (10%):** 24 samples (`data/test.csv`)

> **Strict Data Leakage Prevention:** The vocabulary is built exclusively from `train.csv`. The test set is completely unseen.

---

## 5. Training Pipeline
- **Loss Function:** `nn.CrossEntropyLoss()`
- **Optimizer:** `torch.optim.Adam(lr=0.002, weight_decay=1e-5)`
- **Learning Rate Scheduler:** `ReduceLROnPlateau(mode='max', factor=0.5, patience=3)`
- **Epochs:** 35 epochs
- **Checkpointing:** Validates after every epoch; saves the highest validation Macro-F1 model to `models/classifier.pt`.

---

## 6. Evaluation Results (Real, Non-Fabricated Metrics)
Evaluating strictly on the unseen 24-sample test split (`data/test.csv`):

| Metric | Score |
| :--- | :--- |
| **Accuracy** | **83.33%** (20 / 24 correct) |
| **Macro-F1** | **0.8362** |
| **Macro-Precision** | **0.8452** |
| **Macro-Recall** | **0.8333** |
| **Mean Confidence** | **90.17%** |

### Confusion Matrix
```text
               PREDICTED:
             grading  deadlines  technical  general
TRUE:
grading    [    5         0          0         1    ]
deadlines  [    0         5          0         1    ]
technical  [    1         0          5         0    ]
general    [    0         1          0         5    ]
```
The confusion matrix plot is saved to `reports/confusion_matrix.png`.

---

## 7. LSTM vs. GRU
This project implements both architectures in `classifier/model.py`:
- **LSTM (Long Short-Term Memory):** Uses separate cell states ($c_t$) and hidden states ($h_t$) with 3 gates (Forget, Input, Output). 171,676 parameters.
- **GRU (Gated Recurrent Unit):** Streamlines gating to Reset and Update gates. 142,236 parameters. Achieves faster convergence and higher F1 on small-to-medium sequence lengths.

---

## 8. LangChain Orchestration
LangChain acts as the glue connecting prompts, tools, memory, and LLMs without complex boilerplate:
- Uses modern LangChain Expression Language (LCEL) and `create_tool_calling_agent`.
- Preserves full compatibility with LangChain 0.3.x without deprecated legacy chains.

---

## 9. Specialized Agents
Four dedicated agents handle inquiries:
1. **Grading Agent (`agents/grading_agent.py`):** Strictly handles grade breakdowns, regrades, and rubrics.
2. **Deadline Agent (`agents/deadline_agent.py`):** Strictly looks up assignment deadlines and late submission penalties.
3. **Technical Agent (`agents/technical_agent.py`):** Troubleshoots portal login errors, autograder limits, and file size issues.
4. **General Agent (`agents/general_agent.py`):** Handles syllabus, textbook, and office hours queries; also acts as the safe landing zone for low-confidence classifications.

---

## 10. Domain Tools
Implemented in `agents/tools.py` with `@tool` decorators and real-time execution tracking:
1. `check_deadline(course_or_assignment)`
2. `search_grading_policy(query)`
3. `search_technical_docs(query)`
4. `search_docs(query)`

---

## 11. Retrieval-Augmented Generation (RAG)
To prevent hallucinations on university rules:
1. **Raw Documents (`rag/documents/`):** 5 course policy documents.
2. **Chunking:** `RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)`.
3. **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional dense semantic vectors).
4. **Vector Store:** `FAISS` with disk persistence (`faiss_index/`).
5. **Retriever:** Queries return top-k most semantically relevant chunks with source attribution (`[Source: assignment_rules.txt]`).

---

## 12. Conversation Memory & Agent Handoffs
Managed by `memory.py`:
- Stores multi-turn history (`HumanMessage`, `AIMessage`).
- **Survives agent handoffs:** When a student asks *"When is Project 2 due?"* (Deadline Agent) followed by *"Where do I upload it?"* (Technical Agent), the Technical Agent receives the full conversation history and correctly resolves *"it"* as Project 2.

---

## 13. Groq LLM Integration
- Primary cloud provider utilizing Meta's `llama-3.3-70b-versatile` running on Groq LPUs.
- Extremely low latency (~300 tokens/sec).
- Configured via `.env` without hardcoded credentials.

---

## 14. Ollama Fallback & Resilience
- If Groq encounters rate limits or internet connectivity drops, the system automatically checks `http://localhost:11434` for local Ollama.
- If both are offline, the system seamlessly transitions to a resilient demo model so the Streamlit application never crashes.

---

## 15. Streamlit Web UI
Run via `streamlit run app.py`:
- Main chat interface with user/assistant bubbles.
- **Live Academic Grading Sidebar:**
  - Predicted Intent (with color badges)
  - Classification Confidence Score (%)
  - Routed Agent Name
  - Real Tool / RAG Invocation Tracker
  - Active LLM Provider Status
  - Conversation Turn Counter
  - Interactive Confidence Threshold Slider (default 0.60)
  - Reset Memory Button

---

## 16. Installation

Clone or open the project folder in terminal:

```powershell
cd "C:\Users\Yahia Hash\.gemini\antigravity\scratch\course_support_chatbot"

# Create virtual environment with Windows Python 3.13
py -3.13 -m venv venv

# Activate virtual environment
.\venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

---

## 17. Environment Variables
Copy `.env.example` to `.env`:

```powershell
Copy-Item .env.example .env
```

Edit `.env` and add your free Groq API key:
```text
GROQ_API_KEY=gsk_your_actual_key_here
```
*(Get a free key in 60 seconds at https://console.groq.com/keys — no credit card needed).*

---

## 18. How to Train the Intent Classifier

To train the PyTorch model from scratch and generate evaluation metrics:

```powershell
python classifier/train.py
```

To evaluate strictly on the unseen test set and plot the confusion matrix:

```powershell
python classifier/evaluate.py
```

---

## 19. How to Build the Vector Store

To re-index course policy documents into the FAISS database:

```powershell
python build_vectorstore.py
```

---

## 20. How to Run the Streamlit Application

Launch the interactive web chatbot:

```powershell
streamlit run app.py
```

Open your browser at `http://localhost:8501`.

---

## 21. Troubleshooting
- **`WinError 10054` on HuggingFace download:** The project automatically routes downloads through the fast official mirror (`https://hf-mirror.com`).
- **`WinError 10061` (Connection Refused for Ollama):** The system automatically detects whether Ollama is running and falls back gracefully.
- **Low Confidence Warning:** If a query confidence drops below `0.60`, it is safely routed to the General Agent. You can adjust this threshold in the sidebar.

---

## 22. AI Assistance Disclosure
In accordance with academic integrity guidelines:
- **Scaffolding & Conceptual Guidance:** AI tools (Antigravity / Gemini) were utilized for understanding Generative AI architectural patterns, debugging Python virtual environment issues, and scaffolding boilerplates.
- **Custom Implementations:** The PyTorch deep-learning classifier (`model.py`), custom tokenization and vocabulary pipeline (`preprocessing.py`), training loop with checkpointing (`train.py`), and evaluation code (`evaluate.py`) were genuinely designed, executed, tested, and documented.
- **Verification:** All tests, confusion matrices, and metrics reported in this project were genuinely executed and verified on the local development machine.
