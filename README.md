# Multi-Agent University Course Support Chatbot

A course assistant for CS 301 that answers student questions about deadlines, grading and technical issues. A small PyTorch classifier reads the question and decides which specialist should handle it; a LangChain router dispatches it; the specialist answers using retrieval over the course documents. Streamlit front end.

![Chatbot demo](docs/demo/chatbot-demo.gif)

[Watch the full run (15s)](docs/demo/chatbot-demo.mp4) · [Raw run stream](docs/demo/run-stream.txt)

## The Streamlit interface

![The CS 301 support chatbot running in Streamlit](docs/demo/04-streamlit-ui.png)

The app opens on a chat window with a live diagnostics sidebar. Every turn updates the sidebar with the classifier's predicted intent and confidence, the agent the router picked, the tool call it made, the active LLM provider and the turn count.

| Answered by the Deadline Agent | Answered by the Technical Agent |
|---|---|
| ![A deadline question answered in the UI](docs/demo/05-streamlit-deadline-answer.png) | ![A technical question answered in the UI](docs/demo/06-streamlit-technical-answer.png) |
| "When is project 2 due?" → `deadlines` at 99.99% confidence, Deadline Agent, one `search_docs` RAG call | "The submission portal returns a 500 error" → `technical` at 99.97% confidence, Technical Agent, one `search_docs` RAG call |

<img src="docs/demo/07-streamlit-sidebar.png" width="320" alt="The diagnostics sidebar with its settings open">

The sidebar also holds the settings: a confidence threshold slider (0.10 to 0.95, default 0.60) and a button that resets the chat and the conversation memory.

The screenshots are real captures of `streamlit run app.py`. The answer text in them comes from the built-in demo fallback because no provider key is configured in this environment, while classification, routing, tool calls and retrieval are real.

## How it works

```
question → intent classifier (PyTorch GRU) → confidence gate (0.60)
         → router → Grading / Deadline / Technical / General agent
         → tool call (RAG retriever over rag/documents/) → answer
```

- **Intent classifier.** Embedding + GRU over a small vocabulary, four intents (`grading`, `deadlines`, `technical`, `general`). Trained checkpoint ships in `models/classifier.pt` with its vocabulary, so inference works without retraining.
- **Router.** Reads the intent and confidence; below the threshold everything goes to the general agent with a low-confidence note. Each specialist has its own tools and prompt, and conversation memory is shared across handoffs.
- **RAG.** Course documents (`assignment_rules.txt`, `grading_policy.txt`, `course_faq.txt`, `course_information.txt`, `technical_support.txt`) are chunked, embedded with `all-MiniLM-L6-v2` and searched through a local FAISS index.
- **LLM.** Groq when `GROQ_API_KEY` is set, local Ollama when it is running, otherwise a built-in demo model that returns fixed answers so the app never crashes offline.

## What is verified here, and what is not

Verified on this machine, with the output committed as [`docs/demo/run-stream.txt`](docs/demo/run-stream.txt):

- **Classifier evaluation on the held-out test set** (`python3 -m classifier.evaluate`): 24 test questions, accuracy **0.8333**, macro F1 **0.8362**, macro precision 0.8452, macro recall 0.8333, mean confidence 0.9017. Confusion matrix written to `reports/confusion_matrix.png`.
- **Classification of live queries:** "When is project 2 due?" → `deadlines` (0.9999), "How is the final exam graded?" → `grading` (0.9702), "The submission portal returns a 500 error" → `technical` (0.9997), "What are your office hours?" → `general` (0.9999).
- **Full router pass for three questions:** correct intent, correct specialist (Deadline Agent, Grading Agent, Technical Agent), and a real RAG tool call each time (`search_docs`), with the answer text returned through the agent.
- **The Streamlit UI**, captured above: the chat window, two answered questions with the sidebar diagnostics they produced, and the settings panel.

**Not verified: the LLM leg with a live model.** No `GROQ_API_KEY` and no Ollama daemon exist here, so every answer above came from the built-in demo fallback, which returns fixed strings. The router reports this itself in the `llm_provider` field ("Demo Simulation"), and the demo output and the sidebar screenshots show it. So the plumbing is real (classification, routing, retrieval, agent execution) but the wording of the answers is canned, not generated. With a key in `.env`, the same path calls Groq instead and the answers become model output.

## Run it

```bash
pip install -r requirements.txt          # torch, langchain, sentence-transformers, faiss-cpu, streamlit
python3 -m classifier.evaluate           # metrics on the test split
python3 demo_run.py                      # classification + three router passes, as in the demo
streamlit run app.py                     # the chat interface
```

Optional but needed for real answers: put `GROQ_API_KEY=...` in `.env` (see `config.py` for the rest: model names, threshold, paths).

## Repo layout

```
app.py                 Streamlit chat UI with a diagnostics sidebar
router.py              intent → agent dispatch, confidence gate, memory
classifier/            model, preprocessing, dataset, training, evaluation, inference
agents/                grading, deadline, technical, general agents + tools + LLM selection
rag/                   document loading, embeddings, FAISS vector store, retriever
models/                trained classifier checkpoint and vocabulary
data/                  train/val/test splits and the data generator
reports/               evaluation artefacts (confusion matrix)
docs/demo/             demo video, GIF, stills, Streamlit UI screenshots, raw run stream
demo_run.py            the demo driver used for the recording
```

## Notes

- `requirements.txt` pins `langchain>=0.2,<0.4`; newer 1.x releases moved `AgentExecutor` and break the agents, so the pin matters.
- The demo answers are correct against the course documents because the fallback strings were written to be, not because the model read them. Treat the retrieval + answer quality as untested until a real LLM key is used.

## Author

Yahia Ahmed Kamal (24P0037).
