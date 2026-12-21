"""A tiny pretend LLM so every lesson runs offline, for free, with no API key.

It does NOT think. It follows simple rules:
- If tools are bound and your message mentions weather / plus / times, it asks for a tool.
- If the last message is a tool result, it reports that result.
- If the prompt mentions JSON or comma-separated output, it returns that format.
- Otherwise it echoes your message and says how many messages it can see
  (handy for seeing "memory" grow in lessons 05 and 10).

It is also a nice example of how to write your own LangChain chat model:
subclass BaseChatModel and implement _generate().
"""

from __future__ import annotations

import re
import uuid
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import Field


def _as_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in content)
    return str(content)


def _to_number(text: str) -> float | int:
    value = float(text)
    return int(value) if value.is_integer() else value


def _tool_call(name: str, args: dict) -> dict:
    return {"name": name, "args": args, "id": f"call_{uuid.uuid4().hex[:8]}", "type": "tool_call"}


def _pick_tool_call(text: str, tools: list[dict]) -> dict | None:
    names = {tool["function"]["name"] for tool in tools}
    lower = text.lower()
    numbers = [_to_number(n) for n in re.findall(r"-?\d+(?:\.\d+)?", text)]

    if "get_weather" in names and "weather" in lower:
        match = re.search(r"\bin ([A-Za-z][A-Za-z ]*)", text)
        city = match.group(1).strip() if match else "London"
        return _tool_call("get_weather", {"city": city})

    if len(numbers) >= 2:
        if "multiply" in names and any(w in lower for w in ("times", "multiply", "product", "*")):
            return _tool_call("multiply", {"a": numbers[0], "b": numbers[1]})
        if "add" in names and any(w in lower for w in ("plus", "add", "sum", "+")):
            return _tool_call("add", {"a": numbers[0], "b": numbers[1]})

    return None


class FakeChatModel(BaseChatModel):
    """Rule-based chat model for offline learning."""

    bound_tools: list[dict] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "fake-learning-model"

    def bind_tools(self, tools: list, **kwargs: Any) -> "FakeChatModel":
        # Real models send the tool schemas to the API. We just remember them.
        return FakeChatModel(bound_tools=[convert_to_openai_tool(tool) for tool in tools])

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        reply = self._reply(messages)
        return ChatResult(generations=[ChatGeneration(message=reply)])

    def _reply(self, messages: list[BaseMessage]) -> AIMessage:
        last = messages[-1]
        text = _as_text(last.content)

        if isinstance(last, ToolMessage):
            return AIMessage(content=f"[fake LLM] The tool '{last.name or 'tool'}' returned: {text}")

        if self.bound_tools and isinstance(last, HumanMessage):
            call = _pick_tool_call(text, self.bound_tools)
            if call:
                return AIMessage(content="", tool_calls=[call])

        lower = text.lower()
        if "json" in lower:
            return AIMessage(content='{"name": "Ada Lovelace", "field": "mathematics", "born": 1815}')
        if "comma" in lower:
            return AIMessage(content="apple, banana, cherry, mango, grape")

        turns = sum(1 for m in messages if not isinstance(m, SystemMessage))
        snippet = text if len(text) <= 80 else text[:77] + "..."
        return AIMessage(
            content=f'[fake LLM] You said: "{snippet}". I can see {turns} message(s) in this conversation.'
        )
