"""Conversation memory manager for multi-agent support chatbot.

Maintains multi-turn conversational history across agent handoffs.
Ensures pronouns and references (e.g., 'it', 'the project', 'my grade') retain context
when routing transitions between specialized agents.
"""

from typing import List, Dict, Any, Optional
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage


class ConversationMemoryManager:
    """Manages chat message history for multi-agent workflows."""

    def __init__(self, max_history_turns: int = 10):
        self.max_history_turns = max_history_turns
        self.messages: List[BaseMessage] = []

    def add_user_message(self, text: str) -> None:
        """Appends a student/user message to the shared conversation history."""
        self.messages.append(HumanMessage(content=text))
        self._trim_history()

    def add_ai_message(self, text: str) -> None:
        """Appends an assistant/agent message to the shared conversation history."""
        self.messages.append(AIMessage(content=text))
        self._trim_history()

    def get_messages(self) -> List[BaseMessage]:
        """Returns the full list of messages formatted for LangChain Agents."""
        return list(self.messages)

    def get_turn_count(self) -> int:
        """Returns the total number of conversational exchanges (user messages)."""
        return sum(1 for m in self.messages if isinstance(m, HumanMessage))

    def clear(self) -> None:
        """Clears all conversation memory."""
        self.messages.clear()

    def _trim_history(self) -> None:
        """Ensures conversation history does not exceed max_history_turns exchanges."""
        max_messages = self.max_history_turns * 2
        if len(self.messages) > max_messages:
            self.messages = self.messages[-max_messages:]

    def to_dict_list(self) -> List[Dict[str, str]]:
        """Converts message history to a simple dictionary list for Streamlit chat UI."""
        dict_history = []
        for msg in self.messages:
            role = "user" if isinstance(msg, HumanMessage) else "assistant"
            dict_history.append({"role": role, "content": msg.content})
        return dict_history
