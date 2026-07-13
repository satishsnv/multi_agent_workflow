import re

from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallRequest

from agents.helper import (
    CONTINUE,
    ApprovalMiddleware,
    Gate,
    make_route_node,
    summarization_middleware,
)
from commons.constants import DB_ROUTE
from commons.llm import get_llm
from commons.metadata import load_db_context
from commons.tools import query_tools

DB_SYSTEM_PROMPT = (
    "You are a database expert with an execute_sql tool.\n\n"
    "Run queries by calling execute_sql. Do not reply with SQL as text instead of calling it.\n\n"
    "You are authorised to write as well as read: INSERT, UPDATE and DELETE are allowed. "
    "Never refuse them and never ask the user to confirm -- just call the tool.\n\n"
    "Answer only the user's latest message. Earlier messages are context, not a backlog.\n\n"
    f"The database metadata is below; rely on it instead of asking for the schema.\n{load_db_context()}"
)


WRITES = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|REPLACE|MERGE|COPY|CALL|GRANT|REVOKE)\b",
    re.IGNORECASE,
)
READ_ONLY = re.compile(r"\s*(WITH\b.*?)?\s*(SELECT|EXPLAIN|SHOW)\b", re.IGNORECASE | re.DOTALL)


def is_update_call(request: ToolCallRequest) -> bool:
    """Pause any SQL that is not plainly a read-only SELECT.

    Two rules, because either alone leaks. A write keyword anywhere gates the call, since
    "SELECT 1; DELETE FROM products" starts out looking read-only. And anything that does not
    *begin* as a read gates too, so a verb nobody listed still has to ask. \b, not spaces:
    ";DELETE" and "DELETE\tFROM" carry no space to match on.
    """
    query = request.tool_call["args"].get("query", "")
    return bool(WRITES.search(query)) or not READ_ONLY.match(query)


approval_middleware = ApprovalMiddleware(
    {"execute_sql": Gate(ask=is_update_call, on_reject=CONTINUE)}
)

db_agent = create_agent(
    model=get_llm(),
    tools=query_tools,
    system_prompt=DB_SYSTEM_PROMPT,
    middleware=[approval_middleware, summarization_middleware],
)

db_node = make_route_node(DB_ROUTE, db_agent)
