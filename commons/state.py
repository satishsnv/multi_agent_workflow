from typing import Annotated

from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


def merge_route_messages(left: dict | None, right: dict | None) -> dict:
    """route -> that route's own conversation.
    As graph state returns full history, setting is sufficient.
    """
    merged = dict(left or {})
    for route, messages in (right or {}).items():
        merged[route] = messages
    return merged

## route_messages helps in tracking data coming from subagents/subgraphs.
## By default we don't get messages from subagents as it will drop messages while returning.
## rouute_messages helps in tracking messages from specific route so we can pass relevant messages as history
class State(TypedDict):
    """Shared by custom_graph.py and sub_agents.py."""

    messages: Annotated[list, add_messages]
    route: str
    route_messages: Annotated[dict, merge_route_messages]
