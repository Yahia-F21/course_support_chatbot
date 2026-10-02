"""General Course Support Agent.

Role:
    Specialized agent for answering general inquiries about the course syllabus,
    instructor/TA office hours, textbook requirements, prerequisites, and general advice.
    Also serves as the graceful fallback agent when intent classification confidence is low.
"""

from typing import List, Optional
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.language_models.chat_models import BaseChatModel

from agents.tools import search_docs, ALL_TOOLS

GENERAL_SYSTEM_PROMPT = """You are the official University General Course Support Agent.

Your core responsibilities:
1. Answer general student inquiries about the course syllabus, lecture schedule, prerequisites, textbook editions, and office hours.
2. Use the 'search_docs' tool to retrieve verified syllabus and course administrative facts.
3. If the user's intent was ambiguous or classified with low confidence, politely clarify what the student is asking while offering helpful general information.
4. Do NOT hallucinate university rules or policies. If you do not have the answer in your tools, guide the student to the official syllabus or the course website.
"""


def create_general_agent(llm: BaseChatModel, tools: Optional[List] = None) -> AgentExecutor:
    """Creates the General AgentExecutor with tool-calling capabilities and chat history support."""
    # General agent has access to search_docs or all tools when acting as fallback
    agent_tools = tools if tools is not None else [search_docs]

    prompt = ChatPromptTemplate.from_messages([
        ("system", GENERAL_SYSTEM_PROMPT),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])

    agent = create_tool_calling_agent(llm, agent_tools, prompt)
    return AgentExecutor(
        agent=agent,
        tools=agent_tools,
        verbose=True,
        handle_parsing_errors=True,
        return_intermediate_steps=True,
    )
