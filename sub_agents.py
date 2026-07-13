from deepagents.backends import StateBackend
from deepagents.middleware.subagents import CompiledSubAgent, SubAgentMiddleware

from agents.db_agent import db_node
from agents.root_agent import create_root_agent
from agents.search_agent import search_node
from commons.cli import chat
from commons.memory import get_checkpointer
from commons.metadata import table_columns
from commons.state import State

SUPERVISOR_PROMPT = f"""
You are a helpful assistant. Delegate work to a subagent with the `task` tool:

  search - web lookups: current events, recent facts, anything that may have changed.
  db     - anything touching the data below: reading it, counting it, listing it, changing it.

The database holds these tables and columns:
{table_columns()}

Pass the user's request to the subagent as they wrote it. Do not turn it into a brief, do not
tell the subagent how to do its job, and do not ask it for a report -- it knows the schema and
owns its tools. Deletes and updates are allowed: delegate them, never refuse them yourself.

Delegate to exactly one subagent, then answer the user using its result.
If neither subagent fits, delegate to neither: say you could not route the request and what you
can help with.
Answer only the user's latest message. Earlier messages are context, not a backlog.
"""

# name/description are what the supervisor reads to pick a subagent; a bare compiled agent has neither.
sub_agents = SubAgentMiddleware(
    subagents=[
        CompiledSubAgent(
            name="search",
            description="Web lookups: current events, recent facts, anything post-training-cutoff.",
            runnable=search_node,
        ),
        CompiledSubAgent(
            name="db",
            description="Database questions: list tables, inspect schema, generate and run SQL.",
            runnable=db_node,
        ),
    ],
    backend=StateBackend(),  # deepagents' virtual filesystem, not a checkpointer
    state_schema=State,
)

# response_format=None: this root synthesizes the subagent's answer instead of emitting a route.
root_agent = create_root_agent(
    prompt=SUPERVISOR_PROMPT,
    root_middleware=[sub_agents],
    root_checkpointer=get_checkpointer(),
    response_format=None,
    state_schema=State,
)

config = {"configurable": {"user_id": "123", "thread_id": "th123"}}


if __name__ == "__main__":
    chat(root_agent, config)
