from langchain.agents import create_agent

from agents.helper import (
    CONTINUE,
    ApprovalMiddleware,
    Gate,
    make_route_node,
    summarization_middleware,
)
from commons.constants import SEARCH_ROUTE
from commons.llm import get_llm
from commons.tools import search_tools

# Says nothing about approval: approval_middleware gates the call. Asking for permission in
# prose would stop the model calling the tool at all, and a call that never happens is a call
# the gate never sees.
SEARCH_SYSTEM_PROMPT = (
    "You are a helpful assistant with a web search tool.\n\n"
    "Call the search tool for current events or facts that may have changed after your "
    "training cutoff, instead of answering from memory.\n\n"
    "Answer only the user's latest message. Earlier messages are context, not a backlog."
)

# Key must match the tool's .name ("search_tool"), or approval silently never fires.
# Every search is gated, once per turn; declining leaves the model to answer from memory.
approval_middleware = ApprovalMiddleware({"search_tool": Gate(ask=True, on_reject=CONTINUE)})

search_agent = create_agent(
    model=get_llm(),
    tools=search_tools,
    system_prompt=SEARCH_SYSTEM_PROMPT,
    middleware=[approval_middleware, summarization_middleware],
)

search_node = make_route_node(SEARCH_ROUTE, search_agent)
