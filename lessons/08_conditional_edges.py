"""
LESSON 08 - Conditional edges (if/else in a graph)
==================================================

IDEA
  A conditional edge runs a ROUTER function that looks at the state and returns
  the name of the next node. That is how a graph makes decisions.

                        +--> math_expert ----+
      START -> classify +--> weather_expert -+--> END
                        +--> general_chat ---+

  Here the router uses simple keywords so you can predict it. In real apps you
  often ask the LLM to classify instead.

RUN
  uv run lessons/08_conditional_edges.py

DEBUG
  Breakpoint inside route(). Each time it stops, look at state["category"] and
  predict which node runs next. Press F5 to continue and check.
"""

from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from helpers import get_llm, pause, save_graph, section, show_update

llm = get_llm()


class State(TypedDict):
    question: str
    category: str
    answer: str


def classify(state: State) -> dict:
    q = state["question"].lower()
    if any(ch.isdigit() for ch in q) or any(w in q for w in ("plus", "minus", "times", "divide")):
        category = "math"
    elif "weather" in q or "rain" in q:
        category = "weather"
    else:
        category = "general"
    return {"category": category}


def route(state: State) -> Literal["math", "weather", "general"]:
    """The router: it only DECIDES, it does not change the state."""
    print(f"   [route] category is {state['category']!r}")
    return state["category"]


def math_expert(state: State) -> dict:
    reply = llm.invoke(f"You are a math tutor. Answer briefly and show the working: {state['question']}")
    return {"answer": reply.content}


def weather_expert(state: State) -> dict:
    # Not every node needs an LLM. This one is plain Python.
    return {"answer": "I can't check live weather yet - see lesson 11, where an agent uses a weather tool."}


def general_chat(state: State) -> dict:
    reply = llm.invoke(f"Answer in one friendly sentence: {state['question']}")
    return {"answer": reply.content}


def build_graph():
    builder = StateGraph(State)
    builder.add_node("classify", classify)
    builder.add_node("math_expert", math_expert)
    builder.add_node("weather_expert", weather_expert)
    builder.add_node("general_chat", general_chat)

    builder.add_edge(START, "classify")
    # route() returns a key; this dict maps that key to the next node.
    builder.add_conditional_edges(
        "classify",
        route,
        {"math": "math_expert", "weather": "weather_expert", "general": "general_chat"},
    )
    builder.add_edge("math_expert", END)
    builder.add_edge("weather_expert", END)
    builder.add_edge("general_chat", END)
    return builder.compile()


def main() -> None:
    graph = build_graph()
    section("1. The shape of the graph")
    save_graph(graph, "08_conditional_edges")
    pause()

    questions = ["What is 15 times 4?", "Will it rain tomorrow?", "Who wrote Hamlet?"]
    for number, question in enumerate(questions, start=2):
        section(f"{number}. Question: {question}")
        for chunk in graph.stream({"question": question}, stream_mode="updates"):
            show_update(chunk)
        pause()


if __name__ == "__main__":
    main()

# TRY THIS
#  - Add a "translate" category for questions containing "translate" and a new node for it.
