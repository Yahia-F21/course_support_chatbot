"""LLM client initialization with primary Groq, local Ollama fallback, and resilient demo mode.

Architecture:
    Groq (Primary Cloud) ──► Ollama (Local Daemon) ──► Resilient Demo Model
"""

import os
from pathlib import Path
import socket
import sys
from typing import Optional, Tuple
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config

# Load .env file
load_dotenv(config.BASE_DIR / ".env")


def is_groq_configured() -> bool:
    """Checks whether a valid GROQ_API_KEY is present in the environment."""
    key = os.getenv("GROQ_API_KEY", "").strip()
    return bool(key and key != "your_groq_api_key_here" and key.startswith("gsk_"))


def is_ollama_online(host: str = "localhost", port: int = 11434, timeout: float = 0.5) -> bool:
    """Performs a non-blocking TCP socket check to verify if the local Ollama daemon is running."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


class DemoSimulationChatModel(BaseChatModel):
    """Test double implementing bind_tools and generating accurate answers when offline.

    Ensures the chatbot never crashes if the user is offline or hasn't pasted an API key yet.
    """

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        last_msg = messages[-1].content.lower() if messages else ""
        if "deadline" in last_msg or "due" in last_msg or "project 2" in last_msg:
            resp = "Project 2 is officially due October 20, 2026 at 11:59 PM EST on Canvas."
        elif "upload" in last_msg or "portal" in last_msg or "lms" in last_msg:
            resp = "Please upload your project submission via the Canvas assignment portal as a .zip file under 25MB."
        elif "grade" in last_msg or "regrade" in last_msg:
            resp = "Regrade requests must be submitted through Gradescope within 7 days of score publication."
        elif "office hours" in last_msg or "professor" in last_msg:
            resp = "Professor Alan Turing holds office hours Tuesdays and Thursdays 2:00 PM - 4:00 PM in Room 402."
        else:
            resp = "CS 301 is Advanced Computer Systems. Let me know if you need help with grading, deadlines, or technical issues."
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=resp))])

    @property
    def _llm_type(self) -> str:
        return "demo-simulation-chat-model"

    def bind_tools(self, tools, **kwargs):
        return self


def get_primary_groq_llm(
    model_name: Optional[str] = None,
    temperature: float = 0.0,
) -> BaseChatModel:
    """Instantiates the primary Groq LLM."""
    key = os.getenv("GROQ_API_KEY", "").strip()
    return ChatGroq(
        model=model_name or config.GROQ_MODEL,
        api_key=key,
        temperature=temperature,
        max_retries=2,
    )


def get_ollama_fallback_llm(
    model_name: Optional[str] = None,
    temperature: float = 0.0,
) -> BaseChatModel:
    """Instantiates the local Ollama fallback LLM."""
    from langchain_ollama import ChatOllama
    return ChatOllama(
        base_url=config.OLLAMA_BASE_URL,
        model=model_name or config.OLLAMA_MODEL,
        temperature=temperature,
    )


def get_llm(
    model_name: Optional[str] = None,
    temperature: float = 0.0,
) -> Tuple[BaseChatModel, str]:
    """Returns an active LLM along with the provider name ('Groq', 'Ollama', or 'Demo Simulation')."""
    # 1. Primary: Groq Cloud
    if is_groq_configured():
        try:
            llm = get_primary_groq_llm(model_name=model_name, temperature=temperature)
            return llm, "Groq"
        except Exception as e:
            print(f"[Warning] Groq initialization failed: {e}. Trying Ollama fallback...")

    # 2. Fallback: Local Ollama
    if is_ollama_online():
        try:
            llm = get_ollama_fallback_llm(model_name=model_name, temperature=temperature)
            return llm, "Ollama (Fallback Active)"
        except Exception as e:
            print(f"[Warning] Ollama initialization failed: {e}.")

    # 3. Resilient Demo Fallback
    return DemoSimulationChatModel(), "Demo Simulation (Add GROQ_API_KEY in .env for Live LPU)"
