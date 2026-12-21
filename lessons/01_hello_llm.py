"""
LESSON 01 - Talking to an LLM
=============================

IDEA
  A "chat model" takes a list of MESSAGES and returns ONE new message.
    SystemMessage -> instructions for the model (its personality / rules)
    HumanMessage  -> what the user says
    AIMessage     -> what the model replies

RUN
  uv run lessons/01_hello_llm.py

DEBUG (VS Code)
  1. Click left of the line `response = llm.invoke(...)` to set a red breakpoint.
  2. Press F5 and pick "Debug current lesson".
  3. When it stops, press F10 (step over) and look at `response` in the VARIABLES panel.
     Expand it: content, response_metadata, usage_metadata...
"""

from langchain_core.messages import HumanMessage, SystemMessage

from helpers import get_llm, pause, section


def main() -> None:
    section("1. Create a chat model")
    llm = get_llm()
    print("Model class:", type(llm).__name__)
    pause()

    section("2. Send a plain string")
    # A plain string is turned into a single HumanMessage for you.
    response = llm.invoke("Explain what an LLM is in one sentence.")
    print("Reply type   :", type(response).__name__)  # AIMessage
    print("Reply content:", response.content)
    pause()

    section("3. Send a list of messages")
    messages = [
        SystemMessage(content="You are a friendly pirate. Answer in one short sentence."),
        HumanMessage(content="What is Python?"),
    ]
    for message in messages:
        print(f"  sending {type(message).__name__}: {message.content}")
    response = llm.invoke(messages)
    print("Reply:", response.content)
    pause()

    section("4. Look inside the reply")
    print("response_metadata:", response.response_metadata)  # model name, finish reason...
    print("usage_metadata   :", response.usage_metadata)  # token counts (None for the fake model)


if __name__ == "__main__":
    main()

# TRY THIS
#  - Change the SystemMessage to "You are a strict teacher" and run again.
#  - Add an AIMessage and a second HumanMessage to the list to fake a conversation.
