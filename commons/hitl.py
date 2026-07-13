from langgraph.types import Command

DECISIONS = ("approve", "reject")


def ask_decision() -> str:
    """Re-prompt until the answer is one the middleware accepts; anything else raises."""
    while True:
        answer = input("approve or reject: ").strip().lower()
        if answer in DECISIONS:
            return answer
        print(f"please type one of: {', '.join(DECISIONS)}")


def collect_decisions(app, config) -> Command:
    """Answer every pending interrupt, keyed by its id.

    A model can propose several gated calls in one message. ApprovalMiddleware runs per call,
    so each raises its own interrupt, and LangGraph then refuses a bare resume value:
    "When there are multiple pending interrupts, you must specify the interrupt id."
    """
    resume = {}
    for task in app.get_state(config).tasks:
        for pending in task.interrupts:
            decisions = []
            for request in pending.value["action_requests"]:
                print(f"\n{request['name']}({request['args']})")
                decisions.append({"type": ask_decision()})
            resume[pending.id] = {"decisions": decisions}
    return Command(resume=resume)
