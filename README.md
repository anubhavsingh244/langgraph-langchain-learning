# LangChain + LangGraph for Beginners

Twelve small, heavily commented Python lessons that take you from "call an LLM" to
"an agent that uses tools and asks a human for approval". Every lesson prints what is
happening inside, and the repo comes with VS Code debugger settings so you can pause
and look at each step.

It runs **free**:
- **Google Gemini** free tier (get a key in one minute, no credit card), or
- a built-in **fake offline model** when you have no key at all.

## 1. Setup (one time)

1. **Install uv** (a fast Python package manager):
   - Windows (PowerShell): `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
   - Mac/Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`
2. **Get the code and install everything:**
   ```bash
   git clone https://github.com/anubhavsingh244/langgraph-langchain-learning.git
   cd langgraph-langchain-learning
   uv sync
   ```
   `uv sync` downloads Python 3.12 if needed, creates `.venv/`, and installs the packages.
3. **Create your settings file:** `copy .env.example .env` (Windows) or `cp .env.example .env` (Mac/Linux).
4. **Optional, for real answers:** create a free key at https://aistudio.google.com/apikey and paste it
   into `.env` as `GOOGLE_API_KEY=...`. Without a key, the lessons use the fake model.

Check it works: `uv run lessons/01_hello_llm.py`

## 2. The lessons

Do them in order. Read the top of each file first, run it, then change something.

| # | File | You learn |
|---|------|-----------|
| | **LangChain** | |
| 01 | `lessons/01_hello_llm.py` | Chat models and messages (System / Human / AI) |
| 02 | `lessons/02_prompt_templates.py` | Prompts with `{blanks}` |
| 03 | `lessons/03_chains_lcel.py` | Chains with `\|`, plus `invoke`, `batch`, `stream` |
| 04 | `lessons/04_output_parsers.py` | Turning text into lists and dicts |
| 05 | `lessons/05_chat_memory.py` | How chat memory really works |
| 06 | `lessons/06_tools.py` | Tools and tool calls, by hand |
| | **LangGraph** | |
| 07 | `lessons/07_first_graph.py` | State, nodes, edges, `stream` |
| 08 | `lessons/08_conditional_edges.py` | Routing (if/else) |
| 09 | `lessons/09_loops.py` | Loops, reducers, recursion limit |
| 10 | `lessons/10_chatbot_with_memory.py` | Checkpointers and threads |
| 11 | `lessons/11_agent_with_tools.py` | A tool-using agent |
| 12 | `lessons/12_human_in_the_loop.py` | Pause for a human with `interrupt` |

Run any lesson with `uv run lessons/<file>.py`. Run all of them with `uv run python scripts/run_all.py`.

The graph lessons save a diagram to `diagrams/`. GitHub and VS Code (with the recommended
Mermaid extension) draw it as a picture.

## 3. Seeing the flow

- Every lesson prints each section and what goes in and out.
- `StepPrinter` (lessons 03, 04, 11) prints every internal step, indented.
- `show_update` (lessons 07-12) prints what each graph node changed.
- Press **F5** in VS Code to run the open lesson under the debugger.

Full guide: [docs/DEBUGGING.md](docs/DEBUGGING.md). Words and ideas: [docs/CONCEPTS.md](docs/CONCEPTS.md).

## 4. Switching models

Edit `LLM_PROVIDER` in `.env`:

| Value | Uses |
|-------|------|
| `auto` (default) | Gemini if `GOOGLE_API_KEY` is set, else Groq if `GROQ_API_KEY` is set, else fake |
| `gemini` | Google Gemini, model from `GEMINI_MODEL` (default `gemini-2.5-flash`) |
| `groq` | Groq free tier (run `uv add langchain-groq` first) |
| `fake` | Offline rule-based model in `helpers/fake_llm.py`, no internet needed |

The fake model only follows simple rules, so its answers are silly. It still shows the
flow correctly: memory, tool calls, routing and loops all behave like the real thing.

## 5. Project layout

```
lessons/          the 12 lessons - start here
helpers/
  llm.py          get_llm(): picks Gemini / Groq / fake from .env
  fake_llm.py     the offline model (also an example of a custom chat model)
  debug.py        StepPrinter, show_update, save_graph, section, pause
scripts/run_all.py  runs every lesson (also used by GitHub Actions)
docs/             CONCEPTS.md and DEBUGGING.md
.vscode/          debugger settings (press F5)
```

## 6. Troubleshooting

| Problem | Fix |
|---------|-----|
| `ModuleNotFoundError: helpers` | Run `uv sync`, and start lessons with `uv run`, or select `.venv` as the VS Code interpreter |
| `429` / `ResourceExhausted` | You hit Gemini's free per-minute limit. Wait a minute, try `GEMINI_MODEL=gemini-2.5-flash-lite`, or use `LLM_PROVIDER=fake` |
| `API key not valid` | Check `GOOGLE_API_KEY` in `.env` has no quotes or spaces |
| Answers look silly | You are on the fake model. Read the first line of output: `[helpers] Using model: ...` |

Free tier limits change over time. Check https://ai.google.dev/gemini-api/docs/rate-limits.

## 7. Next steps

- `llm.with_structured_output(MyPydanticModel)`: the modern way to get structured data (Gemini supports it).
- `langchain`'s `create_agent`: a ready-made version of the lesson 11 agent.
- LangGraph Studio and LangSmith: visual debugging (see docs/DEBUGGING.md).
- Official docs: https://docs.langchain.com
