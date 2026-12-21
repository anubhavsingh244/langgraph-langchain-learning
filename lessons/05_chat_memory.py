"""
LESSON 05 - Chat memory
=======================

IDEA
  LLMs remember NOTHING between calls. "Memory" just means: every time, you send
  the whole conversation so far. MessagesPlaceholder marks where that history goes.

      [system] + [history...] + [new question]  --> llm

RUN
  uv run lessons/05_chat_memory.py           (scripted demo)
  uv run lessons/05_chat_memory.py --chat    (chat with it yourself, type 'quit' to stop)

DEBUG
  Breakpoint on `history.extend(...)` and watch the `history` list grow each turn.
  (With the fake model, the reply tells you how many messages it received.)
"""

import sys

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from helpers import get_llm, pause, section


def main() -> None:
    llm = get_llm()
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "You are a friendly assistant. Keep answers short."),
            MessagesPlaceholder("history"),  # the past conversation is inserted here
            ("human", "{input}"),
        ]
    )
    chain = prompt | llm
    questions = ["Hi! My name is Anubhav and I love cricket.", "What is my name and what do I love?"]

    section("1. WITHOUT memory (history is always empty)")
    for question in questions:
        reply = chain.invoke({"history": [], "input": question})
        print(f"you: {question}\nbot: {reply.content}\n")
    pause()

    section("2. WITH memory (we keep adding to history)")
    history = []
    for question in questions:
        reply = chain.invoke({"history": history, "input": question})
        print(f"you: {question}\nbot: {reply.content}")
        history.extend([HumanMessage(content=question), AIMessage(content=reply.content)])
        print(f"     (history now holds {len(history)} messages)\n")
    pause()

    if "--chat" in sys.argv:
        section("3. Your turn - type 'quit' to stop")
        while (question := input("you: ").strip()).lower() not in ("quit", "exit"):
            reply = chain.invoke({"history": history, "input": question})
            print("bot:", reply.content)
            history.extend([HumanMessage(content=question), AIMessage(content=reply.content)])


if __name__ == "__main__":
    main()

# NEXT: lesson 10 does the same thing the LangGraph way, with a "checkpointer".
