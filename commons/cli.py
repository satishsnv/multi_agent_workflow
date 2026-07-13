from commons.hitl import collect_decisions
from commons.memory import init_db, log_interaction

QUIT = ("quit", "exit", "q")


def print_events(events, seen: set) -> None:
    """Print each new message once. Ids dedup the parent's copy of a specialist's answer."""
    for _namespace, event in events:
        messages = event.get("messages") or []
        if messages and messages[-1].id not in seen:
            seen.add(messages[-1].id)
            messages[-1].pretty_print()


def stream(app, config, payload):
    return app.stream(payload, config, stream_mode="values", subgraphs=True)


def turn(app, config, user_input: str) -> None:
    seen = set()
    print_events(stream(app, config, {"messages": [{"role": "user", "content": user_input}]}), seen)

    # Resume on the top-level app: it owns the checkpoint the agent interrupted under.
    while app.get_state(config).next:
        print_events(stream(app, config, collect_decisions(app, config)), seen)

    # Mirror the conversation into the queryable messages table.
    log_interaction(config, app.get_state(config).values)


def chat(app, config) -> None:
    """REPL shared by both entry points; they differ only in the app they hand over."""
    init_db()
    print("hello there! How can I assist you today?")
    while True:
        try:
            user_input = input("User: ")
        except (EOFError, KeyboardInterrupt):
            break
        if user_input.lower() in QUIT:
            break
        turn(app, config, user_input)
    print("\nGoodbye!")
