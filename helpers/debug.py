"""Debugging helpers that make the invisible flow of LangChain/LangGraph visible."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage

if os.name == "nt":
    os.system("")  # turns on colour support in older Windows terminals

_USE_COLOR = not os.getenv("NO_COLOR")


def _c(code: str) -> str:
    return code if _USE_COLOR else ""


RESET, BOLD = _c("\033[0m"), _c("\033[1m")
BLUE, GREEN, MAGENTA, YELLOW, CYAN, RED = (
    _c("\033[34m"), _c("\033[32m"), _c("\033[35m"), _c("\033[33m"), _c("\033[36m"), _c("\033[31m"),
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DIAGRAMS_DIR = PROJECT_ROOT / "diagrams"


# ---------------------------------------------------------------- printing utils

def _truncate(text: str, max_len: int) -> str:
    text = text.replace("\n", " ")
    return text if len(text) <= max_len else text[: max_len - 3] + "..."


def fmt(value: Any, max_len: int = 300) -> str:
    """Turn messages, dicts and lists into short, readable one-line text."""
    if isinstance(value, BaseMessage):
        text = f"{type(value).__name__}({value.content!r})"
        tool_calls = getattr(value, "tool_calls", None)
        if tool_calls:
            calls = ", ".join(f"{tc['name']}({tc['args']})" for tc in tool_calls)
            text += f" tool_calls=[{calls}]"
        return _truncate(text, max_len)
    if hasattr(value, "to_messages"):  # a PromptValue produced by a prompt template
        return fmt(value.to_messages(), max_len)
    if isinstance(value, dict):
        inner = ", ".join(f"{k}: {fmt(v, max_len)}" for k, v in value.items())
        return _truncate("{" + inner + "}", max_len)
    if isinstance(value, (list, tuple)):
        return _truncate("[" + ", ".join(fmt(v, max_len) for v in value) + "]", max_len)
    return _truncate(repr(value) if isinstance(value, str) else str(value), max_len)


def section(title: str) -> None:
    """Print a big banner so you can see where each part of a lesson starts."""
    line = "=" * 70
    print(f"\n{BOLD}{line}\n {title}\n{line}{RESET}")


def pause(message: str = "Press Enter to continue...") -> None:
    """Wait for Enter, but only when LEARN_PAUSE=1 (so scripts never hang by surprise)."""
    if os.getenv("LEARN_PAUSE") == "1":
        input(f"{YELLOW}{message}{RESET}")


# ---------------------------------------------------------------- LangChain callback

def _name(serialized: dict | None, kwargs: dict, default: str) -> str:
    serialized = serialized or {}
    ids = serialized.get("id") or [default]
    return kwargs.get("name") or serialized.get("name") or ids[-1]


class StepPrinter(BaseCallbackHandler):
    """Prints every step LangChain runs, indented to show what runs inside what.

    Use it like this:
        chain.invoke(inputs, config={"callbacks": [StepPrinter()]})

    > START  = a step begins (with its input)
    < END    = a step finishes (with its output)
    LLM CALL = the exact messages sent to the model
    TOOL     = a tool being called
    """

    def __init__(self, max_len: int = 300):
        self.max_len = max_len
        self._depth: dict = {}
        self._names: dict = {}
        self._hidden: set = set()

    def _start(self, run_id, parent_run_id, tags, name: str) -> str | None:
        parent_depth = self._depth.get(parent_run_id, -1)
        hidden = bool(tags) and "langsmith:hidden" in tags  # LangGraph internals
        self._depth[run_id] = parent_depth if hidden else parent_depth + 1
        self._names[run_id] = name
        if hidden:
            self._hidden.add(run_id)
            return None
        return "    " * max(self._depth[run_id], 0)

    def _end(self, run_id) -> str | None:
        if run_id in self._hidden:
            return None
        return "    " * max(self._depth.get(run_id, 0), 0)

    # chains / runnables / graph nodes
    def on_chain_start(self, serialized, inputs, *, run_id, parent_run_id=None, tags=None, **kwargs):
        name = _name(serialized, kwargs, "chain")
        pad = self._start(run_id, parent_run_id, tags, name)
        if pad is not None:
            print(f"{pad}{BLUE}> START {name}{RESET}  input: {fmt(inputs, self.max_len)}")

    def on_chain_end(self, outputs, *, run_id, **kwargs):
        pad = self._end(run_id)
        if pad is not None:
            print(f"{pad}{GREEN}< END   {self._names.get(run_id, 'chain')}{RESET}  output: {fmt(outputs, self.max_len)}")

    def on_chain_error(self, error, *, run_id, **kwargs):
        pad = self._end(run_id)
        if pad is not None:
            print(f"{pad}{RED}! ERROR in {self._names.get(run_id, 'chain')}: {error!r}{RESET}")

    # chat models
    def on_chat_model_start(self, serialized, messages, *, run_id, parent_run_id=None, tags=None, **kwargs):
        name = _name(serialized, kwargs, "chat model")
        pad = self._start(run_id, parent_run_id, tags, name)
        if pad is not None:
            print(f"{pad}{MAGENTA}> LLM CALL {name}{RESET}  messages: {fmt(messages[0], self.max_len)}")

    def on_llm_end(self, response, *, run_id, **kwargs):
        pad = self._end(run_id)
        if pad is not None:
            generation = response.generations[0][0]
            message = getattr(generation, "message", None)
            output = fmt(message if message is not None else generation.text, self.max_len)
            print(f"{pad}{MAGENTA}< LLM REPLY{RESET}  {output}")

    def on_llm_error(self, error, *, run_id, **kwargs):
        print(f"{RED}! LLM ERROR: {error!r}{RESET}")

    # tools
    def on_tool_start(self, serialized, input_str, *, run_id, parent_run_id=None, tags=None, **kwargs):
        name = _name(serialized, kwargs, "tool")
        pad = self._start(run_id, parent_run_id, tags, name)
        if pad is not None:
            print(f"{pad}{YELLOW}> TOOL {name}{RESET}  input: {fmt(input_str, self.max_len)}")

    def on_tool_end(self, output, *, run_id, **kwargs):
        pad = self._end(run_id)
        if pad is not None:
            print(f"{pad}{YELLOW}< TOOL {self._names.get(run_id, 'tool')}{RESET}  output: {fmt(output, self.max_len)}")


# ---------------------------------------------------------------- LangGraph helpers

def show_update(chunk: dict) -> None:
    """Pretty-print one chunk from graph.stream(..., stream_mode="updates").

    Each chunk looks like {"node_name": {what the node returned}}.
    """
    for node, update in chunk.items():
        if node == "__interrupt__":
            print(f"{YELLOW}{BOLD}|| GRAPH PAUSED (interrupt) - waiting for a human{RESET}")
            for item in update:
                print(f"    interrupt value: {fmt(getattr(item, 'value', item))}")
            continue

        print(f"{CYAN}{BOLD}-> node '{node}' finished and returned:{RESET}")
        if not update:
            print("    (nothing - the state was not changed)")
            continue
        for key, value in update.items():
            if key == "messages" and isinstance(value, list):
                for message in value:
                    print(f"    messages += {fmt(message)}")
            else:
                print(f"    {key} = {fmt(value)}")


def save_graph(graph: Any, name: str) -> Path:
    """Save a Mermaid diagram of a compiled LangGraph to diagrams/<name>.md.

    GitHub renders Mermaid automatically. In VS Code, install the
    "Markdown Preview Mermaid Support" extension, or paste the text at https://mermaid.live
    """
    mermaid = graph.get_graph().draw_mermaid()
    DIAGRAMS_DIR.mkdir(exist_ok=True)
    path = DIAGRAMS_DIR / f"{name}.md"
    path.write_text(f"# Graph: {name}\n\n```mermaid\n{mermaid}\n```\n", encoding="utf-8")
    print(f"{CYAN}Graph diagram saved to {path}{RESET}")
    print(mermaid)
    return path
