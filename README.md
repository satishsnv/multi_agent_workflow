# Multi-agent workflow

A routing workflow: a root agent sends each user turn to one specialist — web search or database.
The same two specialists are wired up two ways, and the behaviour in both lives in **middleware**.

| | `custom_graph.py` | `sub_agents.py` |
| --- | --- | --- |
| Built with | LangGraph `StateGraph` | LangChain `create_agent` + deepagents |
| Root | classifier returning a route | supervisor that delegates, then answers |
| Specialists reached by | conditional edge to a node | deepagents subagents middleware |

Same agents, same `State`, either driver.

## Middleware

Each specialist is a plain `create_agent` whose behaviour comes from its stack:

```python
middleware=[approval_middleware, summarization_middleware]
```

**`ApprovalMiddleware`** ([agents/helper.py](agents/helper.py)) — custom, subclasses `AgentMiddleware`
and implements the `wrap_tool_call` hook, so it sits between the agent and a tool about to run. Each
gated tool gets a `Gate` saying when to ask the user and what to do if they decline: search asks
before every call, while the DB gate reads the SQL first, so a `SELECT` runs free and a `DELETE`
waits.

Why not the built-in `HumanInTheLoopMiddleware`? It hooks `after_model` and interrupts on the model
*proposing* a call, so four searches cost four prompts. `wrap_tool_call` runs at *execution* and the
decision is remembered for the turn: one prompt, however many calls follow.

**`SummarizationMiddleware`** — built-in. Compacts a specialist's history past 20 messages, keeping 6.

**`SubAgentMiddleware`** — deepagents, and the whole of `sub_agents.py`'s wiring. The specialists are
handed to it as `CompiledSubAgent`s (name, description, runnable); it puts a `task` tool on the
supervisor, and the supervisor picks a subagent by calling it. No graph, no edges — the middleware is
the routing.

## Human-in-the-loop

`interrupt()` saves a checkpoint and raises; `Command(resume=...)` replays and the call returns your
decision. The checkpointer *is* the pause — without one the tool call is stranded with nothing to
resume. [commons/hitl.py](commons/hitl.py) answers each pending interrupt by id, since one message
can propose several gated calls.

## State

[commons/state.py](commons/state.py) — custom fields beyond `messages`:

```python
messages:       Annotated[list, add_messages]           # whole conversation
route:          str                                     # what the root decided
route_messages: Annotated[dict, merge_route_messages]   # route -> its own history
```

Each specialist is handed only its own history plus the latest user turn — otherwise it reads the
other specialist's unanswered turns out of the shared log and answers those too. The reducer merges
across routes and replaces within one. `route_messages` also rides through deepagents, which strips
`messages` but not other keys — it is the only reason those subagents remember anything.


## Persistence

`SqliteSaver` restores state on the same `thread_id` — the only thing the graph reads back.
[commons/memory.py](commons/memory.py) also mirrors each turn into a `messages` table for humans: it
survives summarization and deepagents' message wiping, records the `route` per row, and renders tool
calls from `tool_calls`, where the SQL lives.

```bash
uv run python -m commons.memory                    # sessions
uv run python -m commons.memory messages 123_s1    # one conversation
uv run python -m commons.memory search "DELETE"    # grep every thread
```

## Run

```bash
cp .env.template .env    # OPENAI_API_KEY (or ANTHROPIC_API_KEY) and TAVILY_API_KEY
uv sync

uv run python custom_graph.py   # LangGraph: agents as nodes
uv run python sub_agents.py     # supervisor + deepagents subagents
```