"""Grading Support Agent.

Role:
    Specialized agent for answering questions about grades, regrade policies,
    score distributions, rubrics, and penalty appeals.
"""

from typing import List, Optional
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.language_models.chat_models import BaseChatModel

from agents.tools import search_grading_policy, ALL_TOOLS

GRADING_SYSTEM_PROMPT = """You are the official University Grading Support Agent for this course.

Your core responsibilities:
1. Answer student questions regarding homework, project, quiz, and exam grades accurately.
2. Use the 'search_grading_policy' tool to retrieve official grading policies, regrade deadlines, rubric criteria, and weight breakdowns.
3. NEVER invent or assume university policies. If the requested information is not in the tools or documentation, state clearly and honestly that the information is unavailable and advise the student to contact the instructor.
4. Always remain polite, encouraging, and academically rigorous.
"""


def create_grading_agent(llm: BaseChatModel, tools: Optional[List] = None) -> AgentExecutor:
    """Creates the Grading AgentExecutor with tool-calling capabilities and chat history support."""
    agent_tools = tools if tools is not None else [search_grading_policy]

    prompt = ChatPromptTemplate.from_messages([
        ("system", GRADING_SYSTEM_PROMPT),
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
