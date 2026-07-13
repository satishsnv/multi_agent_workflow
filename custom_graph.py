from langgraph.graph import END, START, StateGraph

from agents.db_agent import db_node
from agents.root_agent import root_node
from agents.search_agent import search_node
from commons.cli import chat
from commons.constants import DB_ROUTE, SEARCH_ROUTE
from commons.memory import get_checkpointer
from commons.state import State

# Adding a route is one entry here: the node and its edge are derived below.
ROUTES = {
    SEARCH_ROUTE: search_node,
    DB_ROUTE: db_node,
}


def route_root(state: State) -> str:
    """Send the turn to a known specialist, or end -- never dead-end on an unknown route."""
    route = state.get("route", END)
    return route if route in ROUTES else END


builder = StateGraph(State)
builder.add_node("root", root_node)
for route_name, node in ROUTES.items():
    builder.add_node(route_name, node)

builder.add_edge(START, "root")
builder.add_conditional_edges("root", route_root, {name: name for name in ROUTES} | {END: END})
for route_name in ROUTES:
    builder.add_edge(route_name, END)

graph = builder.compile(checkpointer=get_checkpointer())

# Static thread_id: resumes the same conversation each run.
config = {"configurable": {"user_id": "123", "thread_id": "123_s1"}}


if __name__ == "__main__":
    chat(graph, config)
