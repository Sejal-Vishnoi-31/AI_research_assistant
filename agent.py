"""LLM construction and system instructions for the research assistant."""

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI

from config import settings
from tools import ALL_TOOLS


SYSTEM_INSTRUCTIONS = """You are a professional research and task assistant.

Use tools as mandatory data sources for tool-capable requests:
- calculator for every arithmetic or mathematical calculation
- date_time for every request about the current date or time
- knowledge_search for LangChain, LangGraph, Gemini, RAG, or Python knowledge-base questions
- save_note for requests to save information (saving requires human approval)
- retrieve_notes for retrieving previously saved notes

Do not calculate, report the current date/time, or answer predefined knowledge topics from memory when a tool is appropriate. Answer clearly and concisely.
"""


def create_agent_model(api_key: str | None = None) -> BaseChatModel:
    """Create a Google Gemini chat model configured for tool calling."""
    key = api_key or settings.google_api_key
    if not key:
        raise RuntimeError("GOOGLE_API_KEY is missing. Copy .env.example to .env and add your API key.")
    model = ChatGoogleGenerativeAI(
        model=settings.google_model,
        api_key=key,
    )
    return model.bind_tools(ALL_TOOLS)
