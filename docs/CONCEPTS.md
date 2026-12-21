# Concepts and words

## The big picture

- **LangChain** gives you building blocks: models, prompts, parsers, tools. You snap them
  together in a straight line (a *chain*).
- **LangGraph** lets you arrange steps as a *graph*: steps can branch, loop, remember,
  and pause for a human. Agents are usually built with LangGraph.

A chain (lesson 03):

```mermaid
flowchart LR
    A["dict {topic}"] --> B[prompt template] --> C[chat model] --> D[output parser] --> E[str]
```

An agent (lesson 11):

```mermaid
flowchart LR
    S((START)) --> agent
    agent -- tool calls --> tools
    tools --> agent
    agent -- no tool calls --> E((END))
```

## Glossary

| Word | Meaning | Lesson |
|------|---------|--------|
| LLM / chat model | A model that takes messages and returns one message | 01 |
| Message | One turn: `SystemMessage` (rules), `HumanMessage` (user), `AIMessage` (model), `ToolMessage` (tool result) | 01, 06 |
| Prompt template | A prompt with `{blanks}` filled in from a dict | 02 |
| Runnable | Anything with `.invoke()`, `.batch()`, `.stream()`. Prompts, models, parsers, chains and graphs are all runnables | 03 |
| LCEL | LangChain Expression Language: joining runnables with `\|` | 03 |
| Output parser | Turns model text into Python data | 04 |
| Memory | Sending earlier messages again with each new call | 05, 10 |
| Tool | A Python function the model can ask you to run | 06 |
| Tool call | The model's request: tool name, arguments, id | 06 |
| Callback | Code LangChain calls on every start/end of a step. `StepPrinter` is one | 03 |
| State | The dict passed between graph nodes | 07 |
| Node | A function: state in, changes out | 07 |
| Edge | An arrow from one node to the next | 07 |
| Conditional edge | An arrow chosen at run time by a router function | 08 |
| Reducer | Rule for merging a node's output into the state, e.g. append instead of replace | 09 |
| Recursion limit | Max steps a graph may take (stops infinite loops) | 09 |
| Checkpointer | Saves the state after each step | 10, 12 |
| Thread | One saved conversation, chosen by `thread_id` | 10 |
| Agent | An LLM that loops: think, call tools, look at results, answer | 11 |
| Interrupt | Pause a graph and wait for human input; resume with `Command(resume=...)` | 12 |

## Rules of thumb

1. The model never runs your code. It only asks. Your code (or `ToolNode`) runs it.
2. The model remembers nothing. Memory = resending messages.
3. A node returns only the keys it changes.
4. If something is confusing, print it or put a breakpoint on it.
