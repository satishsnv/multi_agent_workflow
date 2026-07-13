from dataclasses import dataclass
from typing import Callable

from commons.state import State
from langchain.agents.middleware import AgentMiddleware, SummarizationMiddleware
from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableLambda
from langgraph.types import Command, interrupt
from commons.llm import get_llm


CONTINUE = "continue"


@dataclass
class Gate:
    """When to ask the user about a tool, and what the agent does if they say no.

    ask: True (ask on every call), False (never), or a predicate on the call 
    on_reject: CONTINUE hands the model a "declined" tool result, so it answers unaided.
        A callable(request) -> str does the same with wording you choose. None ends the turn.
    """

    ask: bool | Callable = True
    on_reject: str | Callable | None = None


class ApprovalMiddleware(AgentMiddleware):
    """Decide a gated tool once per turn, checked when the call is about to execute.

    LangChain's HumanInTheLoopMiddleware interrupts after the model *proposes* a call, so an
    agent that proposes the same tool four times raises four interrupts. Each one costs an
    approval prompt, and costs an agent invocation too: the interrupt suspends inside the node
    (or, under deepagents, inside the `task` tool), so resuming replays it and re-enters the
    agent. Measured on one request with two proposals -- HITL: 2 prompts, 3 invocations of the
    specialist; here: 1 prompt, 2 invocations.

    Gating at execution and remembering the decision for the rest of the turn is what collapses
    that: one interrupt, whatever the model proposes.
    """

    def __init__(self, gated: dict[str, Gate]):
        super().__init__()
        self.gated = gated

    def _decided_this_turn(self, state, name: str) -> str | None:
        """"approve" / "reject" if the user already answered for this tool, else None.

        Only a call the user actually decided on counts. A call that ran without the gate -- a
        read-only SELECT, say -- leaves a ToolMessage too, and reading that as an approval would
        wave through the DELETE that follows it in the same turn.
        """
        messages = state["messages"]
        start = next(
            (i for i in range(len(messages) - 1, -1, -1) if messages[i].type == "human"), 0
        )
        for message in messages[start:]:
            if message.type == "tool" and message.name == name:
                if message.additional_kwargs.get("rejected"):
                    return "reject"
                if message.additional_kwargs.get("approved"):
                    return "approve"
        return None

    def _rejected(self, request, gate: Gate):
        name = request.tool_call["name"]
        content = (
            gate.on_reject(request)
            if callable(gate.on_reject)
            else f"The user declined the call to `{name}`. Do not retry it. Answer from what "
            "you already know and tell the user the tool was not run."
        )

        message = ToolMessage(
            content=content,
            name=name,
            tool_call_id=request.tool_call["id"],
            additional_kwargs={"rejected": True},
        )
        if gate.on_reject is None:
            return Command(update={"messages": [message], "jump_to": "end"})
        return message

    def wrap_tool_call(self, request, handler):
        gate = self.gated.get(request.tool_call["name"])
        if gate is None or not (gate.ask(request) if callable(gate.ask) else gate.ask):
            return handler(request)

        decided = self._decided_this_turn(request.state, request.tool_call["name"])
        if decided is None:
            decided = interrupt(
                {
                    "action_requests": [
                        {"name": request.tool_call["name"], "args": request.tool_call["args"]}
                    ]
                }
            )["decisions"][0]["type"]

        if decided == "reject":
            return self._rejected(request, gate)

        result = handler(request)
        # Mark it decided, so the next call this turn can tell an approved run from an un-gated one.
        if isinstance(result, ToolMessage):
            result.additional_kwargs["approved"] = True
        return result


def make_route_node(route: str, agent):
    """Bind an agent to its own message channel, so routes never see each other's turns."""

    def node(state: State) -> dict:
        history = (state.get("route_messages") or {}).get(route, [])
        result = agent.invoke({"messages": [*history, state["messages"][-1]]})
        return {
            "messages": [result["messages"][-1]],  # canonical transcript
            "route_messages": {route: result["messages"]},  # this route's history only
        }

    # A Runnable, not a bare function: LangGraph takes it as a node, and deepagents needs
    # the full interface (.with_config at build time, then .invoke).
    return RunnableLambda(node, name=f"{route}_node")


summarization_middleware = SummarizationMiddleware(
    model=get_llm(),
    trigger=("messages", 20),
    keep=("messages", 6),
)
