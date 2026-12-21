"""
LESSON 04 - Output parsers: turning text into Python data
=========================================================

IDEA
  An LLM always replies with TEXT. Your program usually wants a list or a dict.
  An OUTPUT PARSER does two jobs:
    1. get_format_instructions() -> text you add to the prompt ("reply as JSON like...")
    2. invoke(reply)             -> converts the reply into Python data

RUN
  uv run lessons/04_output_parsers.py

DEBUG
  Breakpoint on `result = json_chain.invoke(...)`, then F11 (step into) a few times
  with the "step INTO LangChain" debug config to see the parser at work.
"""

from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import CommaSeparatedListOutputParser, JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from helpers import StepPrinter, get_llm, pause, section


class Person(BaseModel):
    """The shape of the data we want back."""

    name: str = Field(description="full name")
    field: str = Field(description="what they are famous for")
    born: int = Field(description="year of birth")


def main() -> None:
    llm = get_llm()

    section("1. Text -> Python list")
    list_parser = CommaSeparatedListOutputParser()
    print("Format instructions added to the prompt:\n ", list_parser.get_format_instructions())
    list_prompt = ChatPromptTemplate.from_template("List 5 {things}.\n{format_instructions}").partial(
        format_instructions=list_parser.get_format_instructions()
    )
    list_chain = list_prompt | llm | list_parser
    fruits = list_chain.invoke({"things": "fruits"})
    print("Result:", fruits, "| type:", type(fruits).__name__, "| first item:", fruits[0])
    pause()

    section("2. Text -> Python dict (JSON)")
    json_parser = JsonOutputParser(pydantic_object=Person)
    json_prompt = ChatPromptTemplate.from_template(
        "Describe the famous person {name}.\n{format_instructions}"
    ).partial(format_instructions=json_parser.get_format_instructions())
    json_chain = json_prompt | llm | json_parser
    result = json_chain.invoke({"name": "Ada Lovelace"}, config={"callbacks": [StepPrinter(max_len=150)]})
    print("Result:", result, "| type:", type(result).__name__)
    person = Person(**result)  # pydantic checks the types for us
    print(f"As an object: {person.name} was born in {person.born}")
    pause()

    section("3. What happens when the model ignores the format?")
    try:
        JsonOutputParser().invoke("Sure! Here is some info, but not as JSON.")
    except OutputParserException as error:
        print("OutputParserException:", str(error)[:120], "...")
        print("In real apps you retry, or use llm.with_structured_output(Person) (see README).")


if __name__ == "__main__":
    main()

# TRY THIS
#  - Add a field `nationality: str` to Person and run again (with Gemini).
