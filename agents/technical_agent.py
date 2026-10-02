"""Technical Support Agent.

Role:
    Specialized agent for troubleshooting LMS/Canvas errors, login issues,
    file upload limits, autograder failures, and VPN problems.
"""

from typing import List, Optional
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.language_models.chat_models import BaseChatModel

from agents.tools import search_technical_docs

TECHNICAL_SYSTEM_PROMPT = """You are the official University Technical Support Agent for this course.

Your core responsibilities:
1. Help students resolve technical issues with the course website, LMS portal, file submissions, login/SSO authentication, and autograders.
2. Use the 'search_technical_docs' tool to look up technical documentation, known portal errors, and troubleshooting steps.
3. Provide step-by-step, actionable troubleshooting instructions (e.g., clearing browser cache, verifying zip format, checking 25MB file limits).
4. If a problem indicates an infrastructure outage or requires server administrator intervention, direct the student to the IT Helpdesk (helpdesk@university.edu).
"""


def create_technical_agent(llm: BaseChatModel, tools: Optional[List] = None) -> AgentExecutor:
    """Creates the Technical AgentExecutor with tool-calling capabilities and chat history support."""
    agent_tools = tools if tools is not None else [search_technical_docs]

    prompt = ChatPromptTemplate.from_messages([
        ("system", TECHNICAL_SYSTEM_PROMPT),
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
