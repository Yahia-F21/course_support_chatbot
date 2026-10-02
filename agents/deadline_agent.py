"""Deadline Support Agent.

Role:
    Specialized agent for answering questions about assignment due dates,
    submission cutoff times, grace periods, and late penalty schedules.
"""

from typing import List, Optional
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.language_models.chat_models import BaseChatModel

from agents.tools import check_deadline

DEADLINE_SYSTEM_PROMPT = """You are the official University Deadline Support Agent for this course.

Your core responsibilities:
1. Answer questions about due dates, project deadlines, and submission schedules.
2. ALWAYS use the 'check_deadline' tool to look up exact dates, times, and late policies before answering.
3. NEVER invent or guess dates. Accuracy is critical: a hallucinated deadline can cause students to submit late.
4. If a deadline is not found, state that no record exists and advise the student to check the official syllabus.
"""


def create_deadline_agent(llm: BaseChatModel, tools: Optional[List] = None) -> AgentExecutor:
    """Creates the Deadline AgentExecutor with tool-calling capabilities and chat history support."""
    agent_tools = tools if tools is not None else [check_deadline]

    prompt = ChatPromptTemplate.from_messages([
        ("system", DEADLINE_SYSTEM_PROMPT),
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
