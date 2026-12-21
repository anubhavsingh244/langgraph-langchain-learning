"""
LESSON 11 - An agent: LLM + tools in a loop
===========================================

IDEA
  An AGENT is the lesson 06 tool loop turned into a graph:

      START -> agent --(asked for a tool?)--> tools --+
                 ^                                     |
                 +-------------------------------------+
                 |
                 +--(no tool call)--> END

    agent       : the LLM decides - answer, or request a tool
    ToolNode    : a prebuilt node that runs the requested tools
    tools_condition : a prebuilt router - "tools" if there are tool calls, else END

RUN
  uv run lessons/11_agent_with_tools.py

DEBUG
  Breakpoints in agent() and in multiply(). Press F5 repeatedly and note the
  order: agent -> multiply -> agent -> END.
"""

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from helpers import StepPrinter, pause, get_llm, save_graph, section, show_update


@tool
def add(a: float, b: float) -> float:
    """Add two numbers."""
    return a + b


@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers."""
    return a * b


@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    fake_data = {"london": "rainy, 12C", "paris": "sunny, 22C", "delhi": "hot, 38C"}
    return fake_data.get(city.lower(), f"no data for {city}, let's say cloudy, 18C")


TOOLS = [add, multiply, get_weather]
llm_with_tools = get_llm().bind_tools(TOOLS)
SYSTEM = SystemMessage(content="You are a helpful assistant. Use the tools for maths and weather.")


def agent(state: MessagesState) -> dict:
    reply = llm_with_tools.invoke([SYSTEM] + state["messages"])
    return {"messages": [reply]}


def build_graph():
    builder = StateGraph(MessagesState)
    builder.add_node("agent", agent)
    builder.add_node("tools", ToolNode(TOOLS))
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition)  # -> "tools" or END
    builder.add_edge("tools", "agent")  # after running tools, let the LLM look again
    return builder.compile()


def main() -> None:
    graph = build_graph()
    section("1. The shape of the agent")
    save_graph(graph, "11_agent_with_tools")
    pause()

    for number, question in enumerate(["What is 23 times 19?", "What's the weather in Paris?", "Say hello!"], 2):
        section(f"{number}. {question}")
        for chunk in graph.stream({"messages": [HumanMessage(content=question)]}, stream_mode="updates"):
            show_update(chunk)
        pause()

    section("5. Same agent, every internal step printed")
    graph.invoke(
        {"messages": [HumanMessage(content="What is 5 plus 8?")]},
        config={"callbacks": [StepPrinter(max_len=160)]},
    )


if __name__ == "__main__":
    main()

# TRY THIS
#  - Write a new @tool (e.g. a currency converter), add it to TOOLS, and ask about it.
#  - With Gemini, ask "What is 3 plus 4, then multiply the answer by 10?" and count the loops.
#  - Shortcut: langchain's create_agent / langgraph's create_react_agent build this same graph for you.
