"""
LESSON 10 - A chatbot graph with memory (checkpointer + threads)
================================================================

IDEA
  MessagesState is a ready-made state with one key, "messages", whose reducer
  APPENDS new messages. A CHECKPOINTER saves the state after every step.
  A THREAD ID chooses which saved conversation to continue.

      same thread_id      -> the bot remembers
      different thread_id -> a fresh conversation

  Compare with lesson 05, where we kept the history list ourselves.

RUN
  uv run lessons/10_chatbot_with_memory.py

DEBUG
  Breakpoint in chatbot(). Check len(state["messages"]) - it grows on thread-1
  but starts from 1 again on thread-2.
"""

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph

from helpers import get_llm, pause, save_graph, section

llm = get_llm()
SYSTEM = SystemMessage(content="You are a friendly assistant. Keep answers to one sentence.")


def chatbot(state: MessagesState) -> dict:
    print(f"   [chatbot] I received {len(state['messages'])} message(s) from the saved state")
    reply = llm.invoke([SYSTEM] + state["messages"])
    return {"messages": [reply]}  # appended, not replaced, because of MessagesState's reducer


def build_graph():
    builder = StateGraph(MessagesState)
    builder.add_node("chatbot", chatbot)
    builder.add_edge(START, "chatbot")
    builder.add_edge("chatbot", END)
    return builder.compile(checkpointer=MemorySaver())  # MemorySaver keeps state in RAM


def chat(graph, thread_id: str, text: str) -> None:
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke({"messages": [HumanMessage(content=text)]}, config)
    print(f"[{thread_id}] you: {text}")
    print(f"[{thread_id}] bot: {result['messages'][-1].content}\n")


def main() -> None:
    graph = build_graph()
    save_graph(graph, "10_chatbot_with_memory")

    section("1. Conversation on thread-1")
    chat(graph, "thread-1", "Hi! I'm Anubhav and I'm learning LangGraph.")
    chat(graph, "thread-1", "What's my name and what am I learning?")
    pause()

    section("2. A NEW thread knows nothing")
    chat(graph, "thread-2", "What's my name?")
    pause()

    section("3. Look at what the checkpointer saved")
    config = {"configurable": {"thread_id": "thread-1"}}
    snapshot = graph.get_state(config)
    for message in snapshot.values["messages"]:
        print(f"  {type(message).__name__}: {message.content}")
    checkpoints = list(graph.get_state_history(config))
    print(f"thread-1 has {len(checkpoints)} saved checkpoints (one per step).")


if __name__ == "__main__":
    main()

# TRY THIS
#  - Swap MemorySaver for a SQLite checkpointer (uv add langgraph-checkpoint-sqlite)
#    so memory survives restarting the script.
