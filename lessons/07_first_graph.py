"""
LESSON 07 - Your first LangGraph
================================

IDEA
  A chain is a straight line. A GRAPH can branch and loop. It has 3 parts:
    STATE - a dict that is passed from node to node (defined with TypedDict)
    NODES - plain Python functions:  state in  ->  dict of CHANGES out
    EDGES - arrows that say which node runs next (START and END are special)

      START -> make_greeting -> shout -> fun_fact -> END

  A node does NOT return the whole state, only the keys it wants to change.
  LangGraph merges those changes into the state for you.

RUN
  uv run lessons/07_first_graph.py
  Then open diagrams/07_first_graph.md to see the picture of the graph.

DEBUG
  Put breakpoints inside make_greeting() and shout(), press F5, and check the
  `state` variable each time. Watch it gain new keys as it moves through the graph.
"""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from helpers import get_llm, pause, save_graph, section, show_update

llm = get_llm()


class State(TypedDict):
    name: str
    greeting: str
    shout: str
    fun_fact: str


def make_greeting(state: State) -> dict:
    print(f"   [inside make_greeting] state = {state}")
    return {"greeting": f"Hello, {state['name']}!"}


def shout(state: State) -> dict:
    print(f"   [inside shout] state = {state}")
    return {"shout": state["greeting"].upper()}


def fun_fact(state: State) -> dict:
    print("   [inside fun_fact] asking the LLM...")
    reply = llm.invoke(f"Tell me one short fun fact about the name {state['name']}.")
    return {"fun_fact": reply.content}


def build_graph():
    builder = StateGraph(State)
    builder.add_node("make_greeting", make_greeting)
    builder.add_node("shout", shout)
    builder.add_node("fun_fact", fun_fact)
    builder.add_edge(START, "make_greeting")
    builder.add_edge("make_greeting", "shout")
    builder.add_edge("shout", "fun_fact")
    builder.add_edge("fun_fact", END)
    return builder.compile()  # compile() checks the graph and makes it runnable


def main() -> None:
    graph = build_graph()

    section("1. The shape of the graph")
    save_graph(graph, "07_first_graph")
    pause()

    section("2. invoke(): run everything, get the FINAL state")
    final_state = graph.invoke({"name": "Anubhav"})
    print("final state:", final_state)
    pause()

    section("3. stream(mode='updates'): see what EACH node changed")
    for chunk in graph.stream({"name": "Priya"}, stream_mode="updates"):
        show_update(chunk)
    pause()

    section("4. stream(mode='values'): see the WHOLE state after each step")
    for step, state in enumerate(graph.stream({"name": "Rahul"}, stream_mode="values")):
        print(f"  after step {step}: {state}")


if __name__ == "__main__":
    main()

# TRY THIS
#  - Add a node "count_letters" that returns {"letters": len(state["name"])}
#    (add `letters: int` to State, and wire it in with add_edge).
