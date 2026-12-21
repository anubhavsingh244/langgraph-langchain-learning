"""
LESSON 12 - Human in the loop (pause, ask a person, resume)
===========================================================

IDEA
  Some steps need a person's OK (sending an email, spending money...).
  Inside a node, interrupt(value) PAUSES the graph and saves its state
  (a checkpointer is required). Later you resume with Command(resume=answer),
  and interrupt() returns that answer.

      START -> make_plan -> ask_human (PAUSE) --yes--> execute -> END
                                             --no---> cancel  -> END

  IMPORTANT: on resume, the paused node runs again FROM ITS FIRST LINE.
  That is why you will see "[ask_human] pausing..." printed twice.

RUN
  uv run lessons/12_human_in_the_loop.py
  (type yes or no when asked)

DEBUG
  Breakpoint on the `interrupt(...)` line. Step over it on the first run - the
  function stops there. After you answer, the breakpoint is hit AGAIN.
"""

import os
from typing import Literal, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from helpers import get_llm, save_graph, section, show_update

llm = get_llm()


class State(TypedDict):
    request: str
    plan: str
    approved: bool
    result: str


def make_plan(state: State) -> dict:
    plan = llm.invoke(f"Write a one-sentence plan for this task: {state['request']}").content
    return {"plan": plan}


def ask_human(state: State) -> dict:
    print("   [ask_human] pausing...")
    answer = interrupt({"question": "Do you approve this plan? (yes/no)", "plan": state["plan"]})
    print(f"   [ask_human] resumed! The human said: {answer!r}")
    return {"approved": str(answer).strip().lower() in ("y", "yes")}


def route(state: State) -> Literal["execute", "cancel"]:
    return "execute" if state["approved"] else "cancel"


def execute(state: State) -> dict:
    return {"result": f"Done (pretend): {state['plan']}"}


def cancel(state: State) -> dict:
    return {"result": "Cancelled by the human. Nothing was done."}


def build_graph():
    builder = StateGraph(State)
    builder.add_node("make_plan", make_plan)
    builder.add_node("ask_human", ask_human)
    builder.add_node("execute", execute)
    builder.add_node("cancel", cancel)
    builder.add_edge(START, "make_plan")
    builder.add_edge("make_plan", "ask_human")
    builder.add_conditional_edges("ask_human", route, {"execute": "execute", "cancel": "cancel"})
    builder.add_edge("execute", END)
    builder.add_edge("cancel", END)
    return builder.compile(checkpointer=MemorySaver())  # needed so the paused state is saved


def main() -> None:
    graph = build_graph()
    save_graph(graph, "12_human_in_the_loop")
    config = {"configurable": {"thread_id": "approval-1"}}

    section("1. Run until the graph pauses")
    for chunk in graph.stream({"request": "Email my team that the demo moved to Friday"}, config, stream_mode="updates"):
        show_update(chunk)

    snapshot = graph.get_state(config)
    print("\nThe graph is waiting. Next node to run:", snapshot.next)

    section("2. A human decides")
    answer = os.getenv("AUTO_ANSWER") or input("Approve the plan? (yes/no): ")

    section("3. Resume from where it paused")
    for chunk in graph.stream(Command(resume=answer), config, stream_mode="updates"):
        show_update(chunk)

    print("\nFinal result:", graph.get_state(config).values["result"])


if __name__ == "__main__":
    main()

# TRY THIS
#  - Run it twice, answering yes and then no.
#  - Change interrupt() to ask the human to EDIT the plan, and use their text as the new plan.
