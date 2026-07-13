from dataclasses import dataclass

from langchain.agents import create_agent
from langchain_core.messages import AIMessage
from langgraph.graph import END

from commons.constants import DB_ROUTE, SEARCH_ROUTE
from commons.llm import get_llm
from commons.metadata import table_columns
from commons.state import State

# Names only, not the full schema: the router just has to recognise a DB question. Without them
# it cannot know "products" is a table, and sends "list the products" to END.
SYSTEM_PROMPT = f"""
You route a user's message to exactly one specialist.

  SEARCH - web lookups: current events, recent facts, anything that may have changed.
  DB     - questions about the data below: records, counts, listings, updates, SQL.

The database holds these tables and columns:
{table_columns()}

Classify ONLY the message you are given.
Set route to SEARCH or DB, and leave message empty.
If you are not clear which one fits, set route to END and use message to tell the user you
could not route their request and what you can help with.
"""


@dataclass
class Result:
    """Structured output. Plain strs, so they round-trip through msgpack."""

    route: str
    message: str  # only when route is END: nothing else runs, so the root has to reply itself


def create_root_agent(
    prompt: str = SYSTEM_PROMPT,
    root_middleware: list | None = None,
    root_checkpointer=None,
    response_format=Result,
    state_schema=None,
) -> object:
    """Build a root agent. Pass response_format=None for a supervisor that answers rather than routes."""
    return create_agent(
        system_prompt=prompt,
        model=get_llm(),
        response_format=response_format,
        middleware=root_middleware or [],  # not a [] default: it would be shared across calls
        checkpointer=root_checkpointer,
        state_schema=state_schema,
    )


# Built once. root_node runs every turn, and compiling an agent per turn is pure waste.
root_agent = create_root_agent()


def root_node(state: State) -> dict:
    """Classify the latest user turn; on END the root's own reply is the only one the user gets."""
    result = root_agent.invoke({"messages": [state["messages"][-1]]})["structured_response"]
    if result.route in (SEARCH_ROUTE, DB_ROUTE):
        return {"route": result.route}
    return {"route": END, "messages": [AIMessage(content=result.message)]}
