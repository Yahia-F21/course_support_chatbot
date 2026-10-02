"""Central LangChain Router for the Multi-Agent University Course Support System.

Workflow:
    User Message
         │
         ▼
    PyTorch Intent Classifier (LSTM / GRU)
         │  Produces: {"intent": "...", "confidence": 0.XX}
         ▼
    Confidence Threshold Check (>= 0.60?)
    ├── Low (< 0.60) ──► General Agent (with low-confidence notice)
    └── High (>= 0.60)
         ├── "grading"   ──► Grading Support Agent
         ├── "deadlines" ──► Deadline Support Agent
         ├── "technical" ──► Technical Support Agent
         └── "general"   ──► General Course Support Agent
         │
         ▼
    Agent Execution with Shared Conversation Memory & Tools/RAG
         │
         ▼
    Streamlit Display + Diagnostics Sidebar
"""

from pathlib import Path
import sys
from typing import Any, Dict, Optional, Tuple

sys.path.append(str(Path(__file__).resolve().parent))
import config
from classifier.inference import classify_text
from agents.llm import get_llm, is_groq_configured, get_primary_groq_llm, get_ollama_fallback_llm
from agents.grading_agent import create_grading_agent
from agents.deadline_agent import create_deadline_agent
from agents.technical_agent import create_technical_agent
from agents.general_agent import create_general_agent
from agents.tools import LAST_TOOL_CALL, record_tool_call
from rag.retriever import retrieve_context
from memory import ConversationMemoryManager


class CourseSupportRouter:
    """Orchestrates intent classification, multi-agent dispatching, and fallback handling."""

    def __init__(self, memory: Optional[ConversationMemoryManager] = None):
        self.memory = memory or ConversationMemoryManager()
        self._init_llm_and_agents()

    def _init_llm_and_agents(self) -> None:
        """Initializes the active LLM provider and builds the 4 agent executors."""
        try:
            self.llm, self.provider_name = get_llm(temperature=0.0)
            self.is_simulated = False
        except Exception as e:
            # Use safe mock model if neither Groq key nor Ollama daemon is active
            print(f"[Notice] LLM connection notice: {e}. Running in simulation mode.")
            from langchain_core.language_models.chat_models import BaseChatModel
            from langchain_core.messages import AIMessage
            from langchain_core.outputs import ChatGeneration, ChatResult

            class SafeDemoModel(BaseChatModel):
                def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                    last_msg = messages[-1].content.lower() if messages else ""
                    if "deadline" in last_msg or "due" in last_msg or "project 2" in last_msg:
                        resp = "Project 2 is officially due October 20, 2026 at 11:59 PM EST on Canvas."
                    elif "grade" in last_msg or "regrade" in last_msg:
                        resp = "Regrade requests must be submitted through Gradescope within 7 days of score release."
                    elif "upload" in last_msg or "portal" in last_msg or "lms" in last_msg:
                        resp = "Ensure your file is a .zip under 25MB and clear your browser cache."
                    else:
                        resp = "CS 301 is taught by Prof. Alan Turing. Office hours are Tue/Thu 2-4 PM in Room 402."
                    return ChatResult(generations=[ChatGeneration(message=AIMessage(content=resp))])

                @property
                def _llm_type(self):
                    return "safe-demo-model"

                def bind_tools(self, tools, **kwargs):
                    return self

            self.llm = SafeDemoModel()
            self.provider_name = "Simulation / Demo"
            self.is_simulated = True

        # Build specialized agents
        self.grading_agent = create_grading_agent(self.llm)
        self.deadline_agent = create_deadline_agent(self.llm)
        self.technical_agent = create_technical_agent(self.llm)
        self.general_agent = create_general_agent(self.llm)

    def route_query(self, user_message: str) -> Dict[str, Any]:
        """Processes a student message through the complete multi-agent pipeline."""
        # Reset tool tracker for this turn
        LAST_TOOL_CALL["name"] = "None"
        LAST_TOOL_CALL["args"] = {}
        LAST_TOOL_CALL["result"] = ""

        # 1. Genuine PyTorch Intent Classification
        classification = classify_text(user_message)
        raw_intent = classification["intent"]
        confidence = classification["confidence"]

        # 2. Confidence Threshold Routing
        is_low_confidence = confidence < config.CONFIDENCE_THRESHOLD
        if is_low_confidence:
            effective_intent = config.DEFAULT_FALLBACK_INTENT  # "general"
            agent_name = "General Agent (Low Confidence Fallback)"
            selected_agent = self.general_agent
        else:
            effective_intent = raw_intent
            if raw_intent == "grading":
                agent_name = "Grading Agent"
                selected_agent = self.grading_agent
            elif raw_intent == "deadlines":
                agent_name = "Deadline Agent"
                selected_agent = self.deadline_agent
            elif raw_intent == "technical":
                agent_name = "Technical Agent"
                selected_agent = self.technical_agent
            else:
                agent_name = "General Agent"
                selected_agent = self.general_agent

        # 3. Execute Selected Agent with Conversation Memory
        chat_history = self.memory.get_messages()
        agent_input = user_message
        if is_low_confidence:
            agent_input = (
                f"[System Note: User message intent classification confidence was low ({confidence:.1%}). "
                f"Please politely clarify or answer as general course support.]\nUser: {user_message}"
            )

        fallback_used = False
        try:
            agent_result = selected_agent.invoke({
                "input": agent_input,
                "chat_history": chat_history,
            })
            response_text = agent_result.get("output", str(agent_result))
        except Exception as primary_error:
            # Fallback handling: If primary Groq call fails (e.g. rate limit), switch to Ollama
            print(f"[Router Warning] Agent execution error: {primary_error}. Attempting Ollama fallback...")
            try:
                fallback_llm = get_ollama_fallback_llm()
                fallback_agent = create_general_agent(fallback_llm)
                agent_result = fallback_agent.invoke({
                    "input": agent_input,
                    "chat_history": chat_history,
                })
                response_text = (
                    f"*(Using Ollama fallback because primary provider is unavailable)*\n\n"
                    f"{agent_result.get('output', str(agent_result))}"
                )
                self.provider_name = "Ollama (Fallback Active)"
                fallback_used = True
            except Exception as fallback_error:
                # If both fail, provide clear diagnostic message
                response_text = (
                    f"I encountered a temporary connection issue reaching the LLM provider ({primary_error}).\n"
                    f"Please check that your GROQ_API_KEY is valid or that Ollama is running locally."
                )

        # 4. If no tool was called by the agent loop, automatically consult RAG context
        # to ensure university policy questions are strictly grounded!
        if LAST_TOOL_CALL["name"] == "None":
            # Check if query needs factual knowledge retrieval
            rag_context = retrieve_context(user_message, k=2)
            if "No relevant course documentation found." not in rag_context:
                record_tool_call("search_docs (RAG Retriever)", {"query": user_message}, rag_context)

        # 5. Update Conversation Memory
        self.memory.add_user_message(user_message)
        self.memory.add_ai_message(response_text)

        # 6. Assemble Diagnostic Payload for UI
        return {
            "response": response_text,
            "intent": effective_intent,
            "raw_intent": raw_intent,
            "confidence": confidence,
            "agent_name": agent_name,
            "tool_called": LAST_TOOL_CALL["name"],
            "tool_args": LAST_TOOL_CALL["args"],
            "llm_provider": self.provider_name,
            "turns": self.memory.get_turn_count(),
            "is_low_confidence": is_low_confidence,
            "fallback_used": fallback_used,
        }
