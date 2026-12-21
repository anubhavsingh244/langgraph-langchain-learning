# Debugging guide

There are five ways to see what is happening, from simplest to most powerful.

## 1. Read the printed output

Every lesson prints banners (`=== 1. ... ===`) and the inputs and outputs of each part.
The first line tells you which model is in use: `[helpers] Using model: ...`.
Set `LEARN_PAUSE=1` in `.env` to make lessons wait for Enter after each section.

## 2. StepPrinter: print every internal step

Pass it as a callback to any chain, model or graph:

```python
from helpers import StepPrinter
chain.invoke(inputs, config={"callbacks": [StepPrinter()]})
```

Example output from lesson 03:

```
> START RunnableSequence  input: {topic: 'programmers'}
    > START ChatPromptTemplate  input: {topic: 'programmers'}
    < END   ChatPromptTemplate  output: [HumanMessage('Tell me a one-line joke about programmers.')]
    > LLM CALL ChatGoogleGenerativeAI  messages: [HumanMessage('Tell me a one-line joke ...')]
    < LLM REPLY  AIMessage('Why do programmers prefer dark mode? ...')
    > START StrOutputParser  ...
< END   RunnableSequence  output: 'Why do programmers prefer dark mode? ...'
```

Indentation shows nesting: the three steps run inside the sequence.

## 3. LangChain's built-in debug mode

Set `LANGCHAIN_DEBUG=1` in `.env`. LangChain prints everything, including the full
JSON sent to the model. It is noisy, but useful when you need to see exact details.

## 4. The VS Code debugger (breakpoints)

One-time setup:
1. Open the project folder in VS Code (or Kiro).
2. Install the recommended extensions when asked (Python, Python Debugger).
3. `Ctrl+Shift+P` -> **Python: Select Interpreter** -> pick the one in `.venv`.

Then:
1. Open a lesson. Click left of a line number to add a red dot (a **breakpoint**).
2. Press **F5** and choose a configuration:
   - **Debug current lesson**: stops only in your code.
   - **... (step INTO LangChain/LangGraph code)**: lets F11 go inside the libraries.
   - **... (FAKE offline model)**: forces the fake model.
3. When it stops:

| Key | Does |
|-----|------|
| F10 | Step over: run this line, stop at the next |
| F11 | Step into: go inside the function on this line |
| Shift+F11 | Step out: finish this function |
| F5 | Continue to the next breakpoint |

Look at the **Variables** panel for values, the **Call Stack** to see who called what,
and use the **Debug Console** to type expressions such as `state["messages"][-1].content`.

Good places for breakpoints:

| Lesson | Line | What to look at |
|--------|------|-----------------|
| 03 | inside `shout()` | Call Stack: LangChain calling your function |
| 06 | `tool_message = chosen.invoke(call)` | the `call` dict the model produced |
| 07 | inside each node | `state` gaining keys |
| 08 | inside `route()` | which branch will be taken |
| 09 | inside `should_continue()` | `revision` counting up |
| 11 | inside `agent()` | `state["messages"]` growing with tool results |
| 12 | the `interrupt(...)` line | it is hit twice: before pause and on resume |

## 5. LangSmith: a web view of every run (optional, free tier)

1. Sign up at https://smith.langchain.com and create an API key.
2. In `.env` set:
   ```
   LANGSMITH_TRACING=true
   LANGSMITH_API_KEY=your-key
   ```
3. Run any lesson, then open the project `langgraph-langchain-learning` in LangSmith.
   You get a clickable tree of every step with inputs, outputs, timings and tokens.

Tracing sends your prompts and answers to LangSmith. Don't use it with private data.

## Graph diagrams

Lessons 07-12 write `diagrams/<lesson>.md` with a Mermaid diagram of the graph. Open it
in VS Code's Markdown preview (with the Mermaid extension) or paste the text into
https://mermaid.live.
