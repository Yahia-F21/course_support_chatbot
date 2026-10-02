"""Streamlit Web Application for Multi-Agent Course Support Chatbot.

Features:
- Main chat interface with message bubbles and markdown formatting.
- Live academic diagnostics sidebar displaying:
    1. Predicted Intent (PyTorch LSTM/GRU classifier output)
    2. Classification Confidence (%)
    3. Routed Specialized Agent
    4. Tool / RAG Invocations
    5. Active LLM Provider (Groq / Ollama Fallback)
    6. Conversation turn counter
- Configurable confidence threshold slider.
- Session-persistent conversation memory across agent handoffs.
"""

from pathlib import Path
import sys
import streamlit as st

# Ensure project root is in path
sys.path.append(str(Path(__file__).resolve().parent))
import config
from router import CourseSupportRouter

# ------------------------------------------------------------------------------
# 1. Page Configuration
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="CS 301 Multi-Agent Support Chatbot",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------------------
# 2. Session State Initialization
# ------------------------------------------------------------------------------
if "router" not in st.session_state:
    st.session_state.router = CourseSupportRouter()

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "👋 Hello! I am the **CS 301 Multi-Agent Course Support Assistant**.\n\n"
                "I am powered by a custom **PyTorch GRU intent classifier** that automatically routes "
                "your questions to one of 4 specialized support agents:\n"
                "- 📊 **Grading Agent** (Scores, rubrics, regrade requests)\n"
                "- ⏰ **Deadline Agent** (Due dates, cutoffs, late penalties)\n"
                "- 💻 **Technical Agent** (LMS login, file uploads, autograder errors)\n"
                "- 📖 **General Agent** (Syllabus, prerequisites, office hours)\n\n"
                "How can I help you today?"
            ),
        }
    ]

if "diagnostics" not in st.session_state:
    st.session_state.diagnostics = {
        "intent": "None",
        "confidence": 0.0,
        "agent": "Waiting for message",
        "tool": "None",
        "provider": st.session_state.router.provider_name,
        "turns": 0,
        "is_low_confidence": False,
        "fallback_used": False,
    }

# ------------------------------------------------------------------------------
# 3. Sidebar: Academic Grading Diagnostics
# ------------------------------------------------------------------------------
with st.sidebar:
    st.title("🔬 Agent Diagnostics")
    st.caption("Live pipeline inspection for academic grading")

    st.markdown("---")
    diag = st.session_state.diagnostics

    # Intent Metric
    intent_colors = {
        "grading": "🟣 grading",
        "deadlines": "🔴 deadlines",
        "technical": "🟠 technical",
        "general": "🔵 general",
        "None": "⚪ None",
    }
    st.subheader("1. Predicted Intent")
    st.markdown(f"**`{intent_colors.get(diag['intent'], diag['intent'])}`**")

    # Confidence Metric
    st.subheader("2. Confidence Score")
    conf_pct = diag["confidence"] * 100
    st.metric(label="Model Probability", value=f"{conf_pct:.2f}%")
    st.progress(min(max(diag["confidence"], 0.0), 1.0))

    if diag["is_low_confidence"]:
        st.warning(f"⚠️ Confidence below threshold ({config.CONFIDENCE_THRESHOLD:.0%}). Routed to General Agent.")

    st.markdown("---")

    # Routed Agent
    st.subheader("3. Active Agent")
    st.info(f"🤖 **{diag['agent']}**")

    # Tool Execution
    st.subheader("4. Tool / RAG Invocation")
    if diag["tool"] != "None":
        st.success(f"⚙️ **{diag['tool']}**")
    else:
        st.markdown("*No tool triggered*")

    st.markdown("---")

    # Provider & Turns
    st.subheader("5. LLM Provider")
    if diag["fallback_used"] or "Fallback" in diag["provider"]:
        st.warning(f"🔄 **{diag['provider']}**\n*(Primary Groq unavailable)*")
    else:
        st.markdown(f"⚡ **{diag['provider']}**")

    st.subheader("6. Conversation Memory")
    st.metric(label="Conversation Turns", value=f"{diag['turns']} turns")

    st.markdown("---")

    # Interactive Settings & Controls
    with st.expander("⚙️ Configuration"):
        new_thresh = st.slider(
            "Confidence Threshold",
            min_value=0.10,
            max_value=0.95,
            value=config.CONFIDENCE_THRESHOLD,
            step=0.05,
            help="Queries with intent confidence below this cutoff are routed to the General Agent.",
        )
        config.CONFIDENCE_THRESHOLD = new_thresh

        if st.button("🗑️ Reset Chat & Memory", use_container_width=True):
            st.session_state.router.memory.clear()
            st.session_state.messages = [st.session_state.messages[0]]
            st.session_state.diagnostics = {
                "intent": "None",
                "confidence": 0.0,
                "agent": "Waiting for message",
                "tool": "None",
                "provider": st.session_state.router.provider_name,
                "turns": 0,
                "is_low_confidence": False,
                "fallback_used": False,
            }
            st.rerun()

# ------------------------------------------------------------------------------
# 4. Main Chat Interface
# ------------------------------------------------------------------------------
st.title("🎓 CS 301: Multi-Agent Course Support Chatbot")
st.caption("Powered by a Custom PyTorch Intent Classifier, LangChain Multi-Agents, FAISS RAG, and Groq/Ollama")

# Render existing chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat Input & Routing Execution
if user_input := st.chat_input("Ask about grades, deadlines, technical issues, or the syllabus..."):
    # Display student message immediately
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Process through Router Pipeline
    with st.spinner("Classifying intent and routing to specialized agent..."):
        result = st.session_state.router.route_query(user_input)

    # Update live sidebar diagnostics
    st.session_state.diagnostics = {
        "intent": result["intent"],
        "confidence": result["confidence"],
        "agent": result["agent_name"],
        "tool": result["tool_called"],
        "provider": result["llm_provider"],
        "turns": result["turns"],
        "is_low_confidence": result["is_low_confidence"],
        "fallback_used": result["fallback_used"],
    }

    # Display assistant response
    with st.chat_message("assistant"):
        st.markdown(result["response"])

    # Persist assistant response to chat history
    st.session_state.messages.append({"role": "assistant", "content": result["response"]})

    # Rerun to refresh sidebar diagnostics smoothly
    st.rerun()
