"""
LESSON 02 - Prompt templates
============================

IDEA
  Hard-coding prompts gets messy. A PROMPT TEMPLATE is a prompt with {blanks}.
  You fill the blanks with a dict, and it produces the messages for the model.

      {"topic": "loops"}  --> [ChatPromptTemplate] -->  [SystemMessage, HumanMessage]

RUN
  uv run lessons/02_prompt_templates.py

DEBUG
  Put a breakpoint on `prompt_value = template.invoke(...)`, step over it (F10)
  and expand `prompt_value` to see the finished messages.
"""

from langchain_core.prompts import ChatPromptTemplate

from helpers import get_llm, pause, section


def main() -> None:
    llm = get_llm()

    section("1. Build a template")
    template = ChatPromptTemplate.from_messages(
        [
            ("system", "You are a patient teacher. Explain {topic} to a {audience} in 2 sentences."),
            ("human", "{question}"),
        ]
    )
    print("Blanks the template needs:", template.input_variables)
    pause()

    section("2. Fill in the blanks")
    inputs = {"topic": "Python loops", "audience": "10 year old", "question": "What is a for loop?"}
    prompt_value = template.invoke(inputs)
    for message in prompt_value.to_messages():
        print(f"  {type(message).__name__}: {message.content}")
    pause()

    section("3. Send the filled prompt to the model")
    response = llm.invoke(prompt_value)
    print("Reply:", response.content)
    pause()

    section("4. Reuse the same template with different values")
    other = template.invoke({"topic": "recursion", "audience": "senior engineer", "question": "When should I avoid it?"})
    print("Reply:", llm.invoke(other).content)
    pause()

    section("5. A common mistake: forgetting a blank")
    try:
        template.invoke({"topic": "loops"})  # audience and question are missing
    except Exception as error:  # LangChain raises a KeyError here
        print(f"Got {type(error).__name__}: {error}")
        print("Read error messages slowly - they usually tell you exactly what is missing.")


if __name__ == "__main__":
    main()

# TRY THIS
#  - Add a new blank {language} to the system message and pass it in `inputs`.
