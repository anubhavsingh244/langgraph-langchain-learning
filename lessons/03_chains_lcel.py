"""
LESSON 03 - Chains with the | (pipe) operator  (LCEL)
=====================================================

IDEA
  Everything in LangChain is a RUNNABLE: it has .invoke(), .batch() and .stream().
  You join runnables with |  and the output of one becomes the input of the next:

      dict --> [prompt] --> messages --> [llm] --> AIMessage --> [parser] --> str

  This lesson builds the chain BY HAND first, then with |, so you see they are the same.

RUN
  uv run lessons/03_chains_lcel.py

DEBUG
  Section 3 uses StepPrinter, a callback that prints every step as it happens.
  The indentation shows which step runs INSIDE which.
"""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

from helpers import StepPrinter, get_llm, pause, section


def shout(text: str) -> str:
    """A normal Python function we will turn into a chain step."""
    return text.upper()


def main() -> None:
    llm = get_llm()
    prompt = ChatPromptTemplate.from_template("Tell me a one-line joke about {topic}.")
    parser = StrOutputParser()  # AIMessage -> plain string
    inputs = {"topic": "programmers"}

    section("1. The long way: call each step yourself")
    step1 = prompt.invoke(inputs)
    print("after prompt :", type(step1).__name__, step1.to_messages())
    step2 = llm.invoke(step1)
    print("after llm    :", type(step2).__name__, repr(step2.content))
    step3 = parser.invoke(step2)
    print("after parser :", type(step3).__name__, repr(step3))
    pause()

    section("2. The short way: a chain built with |")
    chain = prompt | llm | parser
    print("chain result:", chain.invoke(inputs))
    pause()

    section("3. Watch every step with the StepPrinter callback")
    chain.invoke(inputs, config={"callbacks": [StepPrinter()]})
    pause()

    section("4. Add your own Python function as a step")
    loud_chain = chain | RunnableLambda(shout)
    print(loud_chain.invoke(inputs, config={"callbacks": [StepPrinter()]}))
    pause()

    section("5. batch() = run many inputs, stream() = get the answer piece by piece")
    print("batch:", chain.batch([{"topic": "cats"}, {"topic": "coffee"}]))
    print("stream: ", end="")
    for piece in chain.stream({"topic": "space"}):
        print(piece, end="|", flush=True)  # the | shows where each piece starts
    print()


if __name__ == "__main__":
    main()

# TRY THIS
#  - Put a breakpoint inside shout() and press F5. Look at the Call Stack panel:
#    you are deep inside LangChain, which called YOUR function.
#  - Set LANGCHAIN_DEBUG=1 in .env and run again to see LangChain's own debug output.
