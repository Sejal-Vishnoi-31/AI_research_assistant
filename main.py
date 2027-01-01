"""Command-line interface for the AI Research & Task Assistant."""

from __future__ import annotations

import uuid

from langchain_core.messages import AIMessage
from rich.console import Console
from rich.markdown import Markdown

from graph import AgentGraph


console = Console(soft_wrap=True)


def extract_assistant_text(content: object) -> str:
    """Extract displayable text from string or structured content-block responses."""
    if isinstance(content, str):
        return content.strip()

    if isinstance(content, (list, tuple)):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                text = block.strip()
            elif isinstance(block, dict):
                text = str(block.get("text", "")).strip()
            else:
                text = str(getattr(block, "text", "")).strip()
            if text:
                parts.append(text)
        return "\n".join(parts)

    if isinstance(content, dict):
        text = content.get("text")
        if text is not None:
            return str(text).strip()

    return str(content).strip()


def _print_interrupt(result: dict) -> bool:
    interrupts = result.get("__interrupt__")
    if not interrupts:
        return False
    payload = getattr(interrupts[0], "value", interrupts[0])
    if isinstance(payload, dict):
        print("\n[Approval required]")
        print(payload.get("message", "Approve this action?"))
        print(f"Title: {payload.get('title', '')}")
        print(f"Content: {payload.get('content', '')}")
    else:
        print(f"\n[Approval required] {payload}")
    return True


def main() -> None:
    print("AI Research & Task Assistant")
    print("Type 'exit' or 'quit' to stop.\n")

    try:
        graph = AgentGraph()
    except RuntimeError as exc:
        print(f"Configuration error: {exc}")
        return

    thread_id = str(uuid.uuid4())

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        try:
            result = graph.invoke(user_input, thread_id)
            if _print_interrupt(result):
                answer = input("Approve saving? (yes/no): ").strip().lower()
                approved = answer in {"y", "yes"}
                result = graph.resume(approved, thread_id)

            messages = result.get("messages", [])
            final = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
            if final:
                text = extract_assistant_text(final.content)
                console.print(Markdown(f"**Assistant:** {text}"), soft_wrap=True)
            else:
                print("Assistant: No response was produced.")
        except Exception as exc:
            print(f"Assistant error: {exc}")


if __name__ == "__main__":
    main()
