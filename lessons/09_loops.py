"""
LESSON 09 - Loops and reducers
==============================

IDEA
  Edges can point BACKWARDS, which makes a loop. Here a writer improves a
  slogan, a reviewer checks it, and we loop until we have done 3 versions.

      START -> write -> review --(not done)--> write
                          |
                          +----(done)------> END

  REDUCERS: normally a node's value REPLACES the old one. With
  Annotated[list, operator.add] the new value is ADDED to the list instead.
  That is how `history` keeps every version.

  SAFETY: LangGraph stops runaway loops with `recursion_limit` (default 25 steps).

RUN
  uv run lessons/09_loops.py

DEBUG
  Breakpoint in should_continue(). Watch state["revision"] go 1, 2, 3.
"""

import operator
from typing import Annotated, Literal, TypedDict

from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph

from helpers import get_llm, pause, save_graph, section, show_update

llm = get_llm()
MAX_REVISIONS = 3


class State(TypedDict):
    topic: str
    draft: str
    feedback: str
    revision: int
    history: Annotated[list[str], operator.add]  # reducer: append, don't replace


def write(state: State) -> dict:
    revision = state["revision"] + 1
    if revision == 1:
        prompt = f"Write a short slogan about {state['topic']}."
    else:
        prompt = f"Improve this slogan: '{state['draft']}'. Feedback: {state['feedback']}. Reply with only the slogan."
    draft = llm.invoke(prompt).content
    return {"draft": draft, "revision": revision, "history": [f"v{revision}: {draft}"]}


def review(state: State) -> dict:
    tips = ["make it shorter", "make it funnier", "looks good"]
    return {"feedback": tips[min(state["revision"], len(tips)) - 1]}


def should_continue(state: State) -> Literal["again", "done"]:
    print(f"   [should_continue] revision={state['revision']} of {MAX_REVISIONS}")
    return "done" if state["revision"] >= MAX_REVISIONS else "again"


def build_graph():
    builder = StateGraph(State)
    builder.add_node("write", write)
    builder.add_node("review", review)
    builder.add_edge(START, "write")
    builder.add_edge("write", "review")
    builder.add_conditional_edges("review", should_continue, {"again": "write", "done": END})
    return builder.compile()


def main() -> None:
    graph = build_graph()
    start = {"topic": "drinking water", "revision": 0, "history": []}

    section("1. The shape of the graph (notice the arrow going back)")
    save_graph(graph, "09_loops")
    pause()

    section("2. Run the loop")
    for chunk in graph.stream(start, stream_mode="updates"):
        show_update(chunk)
    pause()

    section("3. The reducer kept every version in `history`")
    final = graph.invoke(start)
    for line in final["history"]:
        print("  ", line)
    pause()

    section("4. What a runaway loop looks like")
    try:
        graph.invoke(start, config={"recursion_limit": 3})  # too few steps on purpose
    except GraphRecursionError as error:
        print("GraphRecursionError:", str(error).splitlines()[0])
        print("If you see this in your own graph, check your loop's exit condition.")


if __name__ == "__main__":
    main()

# TRY THIS
#  - Remove `Annotated[..., operator.add]` (use plain list[str]) and see history keep only one item.
