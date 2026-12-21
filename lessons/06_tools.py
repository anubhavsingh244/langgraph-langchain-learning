"""
LESSON 06 - Tools: letting the LLM ask your code for help
=========================================================

IDEA
  A TOOL is a Python function plus a description. The LLM cannot run code, but it
  can REPLY with "please call tool X with arguments Y" (a tool call). YOU run the
  function and send the result back. Then the LLM writes the final answer.

      you -> llm: "what is 12 times 7?"
      llm -> you: tool_call multiply(a=12, b=7)       <- no text, just a request
      you run multiply(12, 7) = 84
      you -> llm: ToolMessage("84")
      llm -> you: "12 times 7 is 84"

  This lesson does that loop BY HAND. Lesson 11 lets LangGraph do it for you.

RUN
  uv run lessons/06_tools.py

DEBUG
  Breakpoint inside multiply() - it is called by YOUR loop, not by the LLM.
"""

from langchain_core.messages import HumanMessage
from langchain_core.tools import tool

from helpers import fmt, get_llm, pause, section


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
TOOLS_BY_NAME = {t.name: t for t in TOOLS}


def main() -> None:
    section("1. What the @tool decorator created")
    for t in TOOLS:
        print(f"  name={t.name!r}  description={t.description!r}  args={t.args}")
    print("Calling a tool directly:", add.invoke({"a": 2, "b": 3}))
    pause()

    section("2. Give the tools to the model (bind_tools)")
    llm_with_tools = get_llm().bind_tools(TOOLS)
    messages = [HumanMessage(content="What is 12 times 7?")]
    ai_message = llm_with_tools.invoke(messages)
    print("content   :", repr(ai_message.content), " <- often empty when it wants a tool")
    print("tool_calls:", ai_message.tool_calls)
    messages.append(ai_message)
    pause()

    section("3. WE run the requested tools and send back the results")
    for call in ai_message.tool_calls:
        chosen = TOOLS_BY_NAME[call["name"]]
        tool_message = chosen.invoke(call)  # passing the whole call returns a ToolMessage
        print("ran tool ->", fmt(tool_message))
        messages.append(tool_message)
    pause()

    section("4. The model writes the final answer using the tool result")
    for message in messages:
        print("  history:", fmt(message, 120))
    final = llm_with_tools.invoke(messages)
    print("FINAL ANSWER:", final.content)


if __name__ == "__main__":
    main()

# TRY THIS
#  - Change the question to "What's the weather in Paris?".
#  - Ask a question that needs no tool ("Say hi") and check tool_calls is empty.
