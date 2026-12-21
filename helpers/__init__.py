"""Shared helpers used by every lesson.

- get_llm():      gives you a chat model (Gemini, Groq, or an offline fake)
- StepPrinter:    a callback that prints every step a chain/graph runs
- show_update():  pretty-prints what each LangGraph node returned
- save_graph():   saves a Mermaid diagram of a graph to diagrams/
- section(), pause(), fmt(): small printing utilities
"""

import os

from langchain_core.globals import set_debug

from helpers.llm import get_llm  # imported first: it loads your .env file
from helpers.debug import StepPrinter, fmt, pause, save_graph, section, show_update

if os.getenv("LANGCHAIN_DEBUG") == "1":
    set_debug(True)

__all__ = ["get_llm", "StepPrinter", "fmt", "pause", "save_graph", "section", "show_update"]
