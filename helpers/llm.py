"""One place that decides which chat model the lessons use.

Every lesson calls get_llm(). Change LLM_PROVIDER in your .env file to switch
models without touching any lesson code.
"""

import os

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel

from helpers.fake_llm import FakeChatModel

load_dotenv()  # reads the .env file in the project folder into environment variables

_announced = False


def _announce(text: str) -> None:
    global _announced
    if not _announced:
        print(f"[helpers] Using model: {text}")
        _announced = True


def get_llm(temperature: float = 0.0) -> BaseChatModel:
    """Return a LangChain chat model based on the LLM_PROVIDER setting."""
    provider = os.getenv("LLM_PROVIDER", "auto").strip().lower()

    if provider == "auto":
        if os.getenv("GOOGLE_API_KEY"):
            provider = "gemini"
        elif os.getenv("GROQ_API_KEY"):
            provider = "groq"
        else:
            provider = "fake"

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        _announce(f"Google Gemini ({model})")
        # The API key is read automatically from the GOOGLE_API_KEY environment variable.
        return ChatGoogleGenerativeAI(model=model, temperature=temperature)

    if provider == "groq":
        try:
            from langchain_groq import ChatGroq
        except ImportError as error:
            raise ImportError("To use Groq, run: uv add langchain-groq") from error

        model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        _announce(f"Groq ({model})")
        return ChatGroq(model=model, temperature=temperature)

    if provider == "fake":
        _announce("FAKE offline model (set GOOGLE_API_KEY in .env for real answers)")
        return FakeChatModel()

    raise ValueError(f"Unknown LLM_PROVIDER '{provider}'. Use auto, gemini, groq or fake.")
