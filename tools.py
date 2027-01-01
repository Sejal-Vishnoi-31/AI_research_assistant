"""Tools exposed to the research agent."""

from __future__ import annotations

import ast
import json
import operator
from datetime import datetime, timezone
from typing import Callable

from langchain_core.tools import tool
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from config import settings


NOTES_FILE = settings.data_dir / "notes.json"


class CalculatorInput(BaseModel):
    expression: str = Field(..., description="Arithmetic expression using numbers and + - * / % ** ( )")


class KnowledgeInput(BaseModel):
    query: str = Field(..., description="Topic or keyword to search for")


class NoteInput(BaseModel):
    title: str = Field(..., description="Short title for the note")
    content: str = Field(..., description="Information to save")


class TopicInput(BaseModel):
    topic: str = Field(default="", description="Optional topic to filter notes")


_BINARY: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}


def _safe_calculate(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_calculate(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _safe_calculate(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left = _safe_calculate(node.left)
        right = _safe_calculate(node.right)
        if isinstance(node.op, ast.Pow) and (abs(right) > 1000 or abs(left) > 1000):
            raise ValueError("Exponent and base values are limited to 1000")
        return _BINARY[type(node.op)](left, right)
    raise ValueError("Only numbers and basic arithmetic operators are allowed")


@tool("calculator", args_schema=CalculatorInput)
def calculator(expression: str) -> str:
    """Safely evaluate a mathematical expression."""
    try:
        if len(expression) > 200:
            raise ValueError("Expression is too long")
        parsed = ast.parse(expression, mode="eval")
        result = _safe_calculate(parsed)
        if result.is_integer():
            return str(int(result))
        return str(result)
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError) as exc:
        return f"Calculator error: {exc}"


@tool("date_time")
def date_time() -> str:
    """Get the current UTC date and time."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


_KNOWLEDGE = {
    "langchain": "LangChain is a framework for building applications powered by language models, with reusable models, prompts, chains, tools, and agents.",
    "langgraph": "LangGraph is a framework for building stateful, controllable AI workflows as graphs with nodes, edges, shared state, memory, and human-in-the-loop checkpoints.",
    "gemini": "Google Gemini is a family of multimodal AI models accessible through Google's API for chat, reasoning, tools, and structured outputs.",
    "rag": "Retrieval-Augmented Generation combines model reasoning with information retrieved from trusted documents or knowledge stores.",
    "python": "Python is a high-level programming language widely used for AI, machine learning, web development, automation, and data science.",
}


@tool("knowledge_search", args_schema=KnowledgeInput)
def knowledge_search(query: str) -> str:
    """Search the predefined knowledge base for relevant information."""
    query_lower = query.lower()
    matches = [f"{topic.title()}: {text}" for topic, text in _KNOWLEDGE.items()
               if topic in query_lower or any(word in text.lower() for word in query_lower.split())]
    if matches:
        return "\n".join(matches)
    return "No relevant information was found in the predefined knowledge base."


def _load_notes() -> list[dict[str, str]]:
    if not NOTES_FILE.exists():
        return []
    try:
        data = json.loads(NOTES_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def approve_save_note(title: str, content: str) -> str:
    """Save a note after its approval decision has been resolved."""
    if not title.strip() or not content.strip():
        raise ValueError("Both note title and content are required")
    NOTES_FILE.parent.mkdir(parents=True, exist_ok=True)
    notes = _load_notes()
    notes.append({"title": title.strip(), "content": content.strip()})
    NOTES_FILE.write_text(json.dumps(notes, indent=2, ensure_ascii=False), encoding="utf-8")
    return f"Note '{title.strip()}' was saved successfully."


@tool("save_note", args_schema=NoteInput)
def save_note(title: str, content: str) -> str:
    """Request approval and save a note to local storage."""
    decision = interrupt({
        "action": "save_note",
        "title": title,
        "content": content,
        "message": "Approve saving this note?",
    })
    if isinstance(decision, dict) and decision.get("approved") is True:
        try:
            return approve_save_note(title, content)
        except (OSError, ValueError) as exc:
            return f"Unable to save note: {exc}"
    return "Note saving was cancelled. No note was written."


@tool("retrieve_notes", args_schema=TopicInput)
def retrieve_notes(topic: str = "") -> str:
    """Retrieve saved notes, optionally filtered by topic/title."""
    notes = _load_notes()
    if not notes:
        return "No saved notes found."
    needle = topic.lower().strip()
    selected = [n for n in notes if not needle or needle in n["title"].lower() or needle in n["content"].lower()]
    if not selected:
        return f"No saved notes matched '{topic}'."
    return "\n".join(f"- {n['title']}: {n['content']}" for n in selected)


ALL_TOOLS = [calculator, date_time, knowledge_search, save_note, retrieve_notes]
